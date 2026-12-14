use crate::config::UserSettings;
use crate::openai_types::ModelCaps;
use reqwest::Client;
use serde_json::Value;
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
    let is_oc = url::Url::parse(endpoint)
        .ok()
        .and_then(|u| u.host_str().map(|h| h.eq_ignore_ascii_case("opencode.ai") || h.to_ascii_lowercase().ends_with(".opencode.ai")))
        .unwrap_or(false);
    let name = if is_oc { "opencode_models.json" } else { "openrouter_models.json" };
    cache_dir().join(name)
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
    if let Ok(bytes) = serde_json::to_vec(map) { let _ = crate::fs_util::atomic_write(path, bytes); }
}

struct ParsedModel {
    id: String,
    name: String,
    context_length: usize,
    supports_tools: bool,
    price_in: Option<f64>,
    price_cache_read: Option<f64>,
    price_cache_write: Option<f64>,
}

fn val_f64(v: Option<&Value>) -> Option<f64> {
    let v = v?;
    v.as_f64().or_else(|| v.as_str().and_then(|s| s.parse::<f64>().ok()))
}

fn val_usize(v: Option<&Value>) -> Option<usize> {
    let v = v?;
    v.as_u64().map(|n| n as usize).or_else(|| v.as_str().and_then(|s| s.parse::<usize>().ok()))
}

fn prettify_model_id(id: &str) -> String {
    let base = id.rsplit('/').next().unwrap_or(id);
    let base = base.strip_suffix(":free").or_else(|| base.strip_suffix("-free")).unwrap_or(base);
    base.split(['-', '_']).filter(|s| !s.is_empty()).map(|part| {
        let mut c = part.chars();
        match c.next() {
            Some(_) if part.len() <= 3 && part.chars().all(|ch| ch.is_ascii_alphabetic()) => part.to_ascii_uppercase(),
            Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
            None => String::new(),
        }
    }).collect::<Vec<_>>().join(" ")
}

fn clean_display_name(raw_name: Option<&str>, id: &str) -> String {
    let trimmed = raw_name.map(str::trim).filter(|s| !s.is_empty());
    let Some(name) = trimmed else { return prettify_model_id(id); };
    // OpenRouter often prefixes "Anthropic: Claude Sonnet 4" — strip redundant vendor prefix when clear
    let cleaned = name.split_once(": ").map(|(_, rest)| rest.trim()).filter(|r| !r.is_empty()).unwrap_or(name);
    cleaned.strip_suffix(" (free)").or_else(|| cleaned.strip_suffix(" Free")).unwrap_or(cleaned).trim().to_string()
}

fn parse_raw_model(item: &Value) -> Option<ParsedModel> {
    let id = item.get("id")?.as_str()?.trim();
    if id.is_empty() { return None; }
    let name = clean_display_name(item.get("name").and_then(Value::as_str), id);
    let context_length = val_usize(item.get("context_length"))
        .or_else(|| val_usize(item.pointer("/limit/context")))
        .or_else(|| val_usize(item.pointer("/top_provider/context_length")))
        .unwrap_or(0);
    let supports_tools = item.get("supported_parameters")
        .and_then(Value::as_array)
        .is_some_and(|arr| arr.iter().any(|p| p.as_str() == Some("tools")))
        || item.pointer("/capabilities/tools/supported").and_then(Value::as_bool).unwrap_or(false)
        || item.pointer("/capabilities/tools").and_then(Value::as_bool).unwrap_or(false);
    let price_in = val_f64(item.pointer("/pricing/prompt"))
        .or_else(|| val_f64(item.pointer("/cost/text/input/price")))
        .or_else(|| val_f64(item.pointer("/cost/input")));
    let price_cache_read = val_f64(item.pointer("/pricing/input_cache_read"))
        .or_else(|| val_f64(item.pointer("/cost/text/input/cache/read")))
        .or_else(|| val_f64(item.pointer("/cost/cache_read")));
    let price_cache_write = val_f64(item.pointer("/pricing/input_cache_write"))
        .or_else(|| val_f64(item.pointer("/cost/text/input/cache/write")))
        .or_else(|| val_f64(item.pointer("/cost/cache_write")));
    Some(ParsedModel { id: id.to_string(), name, context_length, supports_tools, price_in, price_cache_read, price_cache_write })
}

async fn fetch_raw_models(http: &Client, endpoint: &str) -> anyhow::Result<Vec<ParsedModel>> {
    let resp = http.get(endpoint).timeout(Duration::from_secs(10)).send().await?.error_for_status()?;
    let root: Value = resp.json().await?;
    let arr = root.get("data").and_then(Value::as_array)
        .or_else(|| root.as_array())
        .ok_or_else(|| anyhow::anyhow!("unexpected models payload from {endpoint}"))?;
    Ok(arr.iter().filter_map(parse_raw_model).collect())
}

pub async fn load_or_fetch_catalog(http: &Client, endpoint: &str) -> HashMap<String, ModelCaps> {
    let is_public = endpoint.starts_with("https://openrouter.ai/") || endpoint.starts_with("https://opencode.ai/");
    let cache_path = catalog_cache_path_for(endpoint);
    if is_public && let Some(cached) = read_fresh_catalog(&cache_path, Duration::from_secs(CATALOG_TTL_SECS)) { return cached; }
    let mut out = HashMap::new();
    if let Ok(models) = fetch_raw_models(http, endpoint).await {
        for m in models {
            let cache_read_ratio = match (m.price_in, m.price_cache_read) {
                (Some(i), Some(c)) if i > 0.0 && c > 0.0 => ((c / i) as f32).clamp(0.05, 0.95),
                _ => 0.15,
            };
            out.insert(m.id, ModelCaps {
                context_length: m.context_length,
                supports_cache_write: m.price_cache_write.is_some_and(|v| v > 0.0),
                supports_cache_read: m.price_cache_read.is_some_and(|v| v > 0.0),
                supports_tools: m.supports_tools,
                cache_read_ratio,
            });
        }
        if is_public { write_catalog_atomic(&cache_path, &out); }
    }
    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelOption {
    pub id: String,
    pub name: String,
    pub provider: String,
    pub context_label: String,
    pub free: bool,
}

fn opt(id: &str, name: &str, provider: &str, ctx: &str, free: bool) -> ModelOption {
    ModelOption { id: id.into(), name: name.into(), provider: provider.into(), context_label: ctx.into(), free }
}

pub fn builtin_model_catalog_for(provider: &str) -> Vec<ModelOption> {
    use crate::config::*;
    if provider == "freellmapi" {
        return vec![opt(FREELLMAPI_MODEL, "Auto", "freellmapi", "Auto", true)];
    }
    if provider == "opencode" {
        return vec![
            opt(OPENCODE_DECIDER_MODEL, "Jev 1.13", "opencode", "64K", true),
            opt(OPENCODE_COMPANION_MODEL, "Nemotron 3.5 Super VL", "opencode", "1M", true),
            opt(OPENCODE_EXECUTOR_MODEL, "Muse Ember 1.1", "opencode", "1M", true),
            opt(OPENCODE_RESEARCH_MODEL, "Nemotron 3.5 Lightning", "opencode", "262K", true),
            opt("deepseek-v4.1-flash-free", "DeepSeek V4.1 Flash", "opencode", "256K", true),
            opt("jev-1.14", "Jev 1.14", "opencode", "64K", false),
            opt("muse-ember-1.0", "Muse Ember 1.0", "opencode", "1M", false),
            opt("gpt-6.1-sol", "GPT-6.1 Sol", "opencode", "1M", false),
        ];
    }
    vec![
        opt(DEFAULT_DECIDER_MODEL, "PPLX Decider v1.3", "openrouter", "S1", true),
        opt(DEFAULT_COMPANION_MODEL, "Nemotron 3.5 Super", "openrouter", "1M", true),
        opt(DEFAULT_EXECUTOR_MODEL, "Muse Ember 1.1", "openrouter", "1M", true),
        opt("nvidia/nemotron-3.5-lightning:free", "Nemotron 3.5 Lightning", "openrouter", "1M", true),
        opt("nvidia/nemotron-3.5-super-vl:free", "Nemotron 3.5 Super VL", "openrouter", "1M", true),
        opt("anthropic/claude-sonnet-4", "Claude Sonnet 4", "openrouter", "200K", false),
        opt("openai/gpt-4.1", "GPT-4.1", "openrouter", "1M", false),
    ]
}

pub fn builtin_model_catalog_for_providers(providers: &[String]) -> Vec<ModelOption> {
    let mut out = Vec::new();
    for p in providers { out.extend(builtin_model_catalog_for(p)); }
    sort_catalog(&mut out, providers);
    out
}

fn sort_catalog(list: &mut [ModelOption], priority: &[String]) {
    let rank = |p: &str| priority.iter().position(|x| x == p).unwrap_or(99);
    list.sort_by(|a, b| {
        b.free.cmp(&a.free)
            .then_with(|| rank(&a.provider).cmp(&rank(&b.provider)))
            .then_with(|| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()))
            .then_with(|| a.id.cmp(&b.id))
    });
}

pub async fn fetch_provider_catalog(provider: &str) -> anyhow::Result<Vec<ModelOption>> {
    use crate::config::{DEFAULT_DECIDER_MODEL, DEFAULT_OPENCODE_MODELS_URL, DEFAULT_OPENROUTER_MODELS_URL};
    if provider == "freellmapi" {
        return Ok(builtin_model_catalog_for("freellmapi"));
    }
    let url = if provider == "opencode" { DEFAULT_OPENCODE_MODELS_URL } else { DEFAULT_OPENROUTER_MODELS_URL };
    let models = fetch_raw_models(crate::fs_util::shared_http(), url).await?;
    let mut out = if provider == "opencode" { Vec::new() } else { vec![opt(DEFAULT_DECIDER_MODEL, "PPLX Decider v1.3", "openrouter", "S1", true)] };
    for m in models {
        let ctx = m.context_length;
        let context_label = if ctx >= 1_000_000 { format!("{}M", ctx / 1_000_000) } else if ctx >= 1000 { format!("{}K", ctx / 1000) } else { "-".into() };
        let free = m.id.ends_with(":free") || m.id.ends_with("-free") || m.price_in == Some(0.0);
        out.push(ModelOption { id: m.id, name: m.name, provider: provider.to_string(), context_label, free });
    }
    sort_catalog(&mut out, &[provider.to_string()]);
    Ok(out)
}

/// Fetches live catalogs for all enabled providers concurrently, preserving provider priority order.
pub async fn fetch_catalogs_for_providers(providers: &[String]) -> Vec<ModelOption> {
    let mut handles = Vec::with_capacity(providers.len());
    for p in providers {
        let p_owned = p.clone();
        handles.push(tokio::spawn(async move {
            match fetch_provider_catalog(&p_owned).await {
                Ok(list) if !list.is_empty() => (true, list),
                _ => (false, builtin_model_catalog_for(&p_owned)),
            }
        }));
    }
    let mut merged = Vec::new();
    let mut any_live = false;
    for h in handles {
        if let Ok((live, list)) = h.await {
            any_live |= live;
            merged.extend(list);
        }
    }
    if !any_live { return Vec::new(); }
    sort_catalog(&mut merged, providers);
    merged
}
