use crate::{config::UserSettings, openai_types::ModelCaps};
use reqwest::Client;
use serde_json::Value;
use std::{collections::HashMap, fs, path::{Path, PathBuf}, time::{Duration, SystemTime}};

const CATALOG_TTL_SECS: u64 = 24 * 60 * 60;

pub fn cache_dir() -> PathBuf {
    std::env::var("MOCHI_CACHE_DIR").ok().filter(|v| !v.trim().is_empty())
        .map(PathBuf::from).unwrap_or_else(|| UserSettings::data_dir().join("cache"))
}
pub fn catalog_cache_path_for(endpoint: &str) -> PathBuf {
    cache_dir().join(if crate::config::is_opencode_url(endpoint) { "opencode_models.json" } else { "openrouter_models.json" })
}
pub fn read_fresh_catalog(path: &Path, ttl: Duration) -> Option<HashMap<String, ModelCaps>> {
    if SystemTime::now().duration_since(fs::metadata(path).ok()?.modified().ok()?).ok()? > ttl { return None; }
    let parsed: HashMap<String, ModelCaps> = serde_json::from_slice(&fs::read(path).ok()?).ok()?;
    (!parsed.is_empty()).then_some(parsed)
}
pub fn write_catalog_atomic(path: &Path, map: &HashMap<String, ModelCaps>) {
    if !map.is_empty() && let Ok(bytes) = serde_json::to_vec(map) { let _ = crate::fs_util::atomic_write(path, bytes); }
}

fn first_num<T: std::str::FromStr>(v: &Value, ptrs: &[&str], f: fn(&Value) -> Option<T>) -> Option<T> {
    ptrs.iter().find_map(|p| v.pointer(p).and_then(|x| f(x).or_else(|| x.as_str()?.parse().ok())))
}
fn clean_display_name(raw_name: Option<&str>, id: &str) -> String {
    if let Some(name) = raw_name.map(str::trim).filter(|s| !s.is_empty()) {
        let c = name.split_once(": ").map(|(_, r)| r.trim()).filter(|r| !r.is_empty()).unwrap_or(name);
        return c.strip_suffix(" (free)").or_else(|| c.strip_suffix(" Free")).unwrap_or(c).trim().into();
    }
    let base = id.rsplit('/').next().unwrap_or(id);
    let base = base.strip_suffix(":free").or_else(|| base.strip_suffix("-free")).unwrap_or(base);
    base.split(['-', '_']).filter(|s| !s.is_empty()).map(|p| {
        if p.len() <= 3 && p.chars().all(|ch| ch.is_ascii_alphabetic()) { return p.to_ascii_uppercase(); }
        let mut c = p.chars();
        c.next().map_or_else(String::new, |f| f.to_uppercase().collect::<String>() + c.as_str())
    }).collect::<Vec<_>>().join(" ")
}
fn parse_raw_model(item: &Value) -> Option<(String, String, ModelCaps, bool)> {
    let id = item.get("id")?.as_str()?.trim();
    if id.is_empty() { return None; }
    let pf = |ptrs: &[&str]| first_num(item, ptrs, Value::as_f64);
    let ctx = first_num(item, &["/context_length", "/limit/context", "/top_provider/context_length"], |v| v.as_u64().map(|n| n as usize)).unwrap_or(0);
    let supports_tools = item.get("supported_parameters").and_then(Value::as_array)
        .is_some_and(|a| a.iter().any(|p| p.as_str() == Some("tools")))
        || ["/capabilities/tools/supported", "/capabilities/tools"].iter().any(|p| item.pointer(p).and_then(Value::as_bool).unwrap_or(false));
    let p_in = pf(&["/pricing/prompt", "/cost/text/input/price", "/cost/input"]);
    let p_read = pf(&["/pricing/input_cache_read", "/cost/text/input/cache/read", "/cost/cache_read"]);
    let p_write = pf(&["/pricing/input_cache_write", "/cost/text/input/cache/write", "/cost/cache_write"]);
    let cache_read_ratio = p_in.zip(p_read).filter(|&(i, c)| i > 0.0 && c > 0.0).map_or(0.15, |(i, c)| ((c / i) as f32).clamp(0.05, 0.95));
    let free = id.ends_with(":free") || id.ends_with("-free") || p_in == Some(0.0);
    let caps = ModelCaps {
        context_length: ctx, supports_cache_write: p_write.is_some_and(|v| v > 0.0),
        supports_cache_read: p_read.is_some_and(|v| v > 0.0), supports_tools, cache_read_ratio,
    };
    Some((id.into(), clean_display_name(item.get("name").and_then(Value::as_str), id), caps, free))
}
async fn fetch_raw_models(http: &Client, endpoint: &str) -> anyhow::Result<Vec<(String, String, ModelCaps, bool)>> {
    let resp = crate::http_retry::send_with_retries(
        || http.get(endpoint).timeout(Duration::from_secs(10)), "models catalog", &[1, 2],
    ).await?.error_for_status()?;
    let root: Value = crate::http_retry::read_bounded_json(resp, 8 * 1024 * 1024, "models catalog").await?;
    let arr = root.get("data").and_then(Value::as_array).or_else(|| root.as_array())
        .ok_or_else(|| anyhow::anyhow!("unexpected models payload from {endpoint}"))?;
    Ok(arr.iter().filter_map(parse_raw_model).collect())
}
pub async fn load_or_fetch_catalog(http: &Client, endpoint: &str) -> HashMap<String, ModelCaps> {
    let is_public = endpoint.starts_with("https://openrouter.ai/") || endpoint.starts_with("https://opencode.ai/");
    let cache_path = catalog_cache_path_for(endpoint);
    if is_public && let Some(cached) = read_fresh_catalog(&cache_path, Duration::from_secs(CATALOG_TTL_SECS)) { return cached; }
    let out: HashMap<_, _> = fetch_raw_models(http, endpoint).await.unwrap_or_default().into_iter().map(|(id, _, caps, _)| (id, caps)).collect();
    if is_public { write_catalog_atomic(&cache_path, &out); }
    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelOption { pub id: String, pub name: String, pub provider: String, pub context_label: String, pub free: bool }
fn opt(id: &str, name: &str, provider: &str, ctx: &str, free: bool) -> ModelOption {
    ModelOption { id: id.into(), name: name.into(), provider: provider.into(), context_label: ctx.into(), free }
}
pub fn builtin_model_catalog_for(provider: &str) -> Vec<ModelOption> {
    use crate::config::*;
    let (prov, rows): (&str, &[(&str, &str, &str, bool)]) = match provider {
        "freellmapi" => ("freellmapi", &[(FREELLMAPI_MODEL, "Auto", "Auto", true)]),
        "opencode" => ("opencode", &[
            (OPENCODE_DECIDER_MODEL, "Jev 1.13", "64K", true), (OPENCODE_COMPANION_MODEL, "Nemotron 3.5 Super VL", "1M", true),
            (OPENCODE_EXECUTOR_MODEL, "Muse Ember 1.1", "1M", true), (OPENCODE_RESEARCH_MODEL, "Nemotron 3.5 Lightning", "262K", true),
            ("deepseek-v4.1-flash-free", "DeepSeek V4.1 Flash", "256K", true), ("jev-1.14", "Jev 1.14", "64K", false),
            ("muse-ember-1.0", "Muse Ember 1.0", "1M", false), ("gpt-6.1-sol", "GPT-6.1 Sol", "1M", false),
        ]),
        _ => ("openrouter", &[
            (DEFAULT_DECIDER_MODEL, "PPLX Decider v1.3", "S1", true), (DEFAULT_COMPANION_MODEL, "Nemotron 3.5 Super", "1M", true),
            (DEFAULT_EXECUTOR_MODEL, "Muse Ember 1.1", "1M", true), ("nvidia/nemotron-3.5-lightning:free", "Nemotron 3.5 Lightning", "1M", true),
            ("nvidia/nemotron-3.5-super-vl:free", "Nemotron 3.5 Super VL", "1M", true),
            ("anthropic/claude-sonnet-4", "Claude Sonnet 4", "200K", false), ("openai/gpt-4.1", "GPT-4.1", "1M", false),
        ]),
    };
    rows.iter().map(|&(id, name, ctx, free)| opt(id, name, prov, ctx, free)).collect()
}
pub fn builtin_model_catalog_for_providers(providers: &[String]) -> Vec<ModelOption> {
    let mut out: Vec<_> = providers.iter().flat_map(|p| builtin_model_catalog_for(p)).collect();
    sort_catalog(&mut out, providers);
    out
}
fn sort_catalog(list: &mut [ModelOption], priority: &[String]) {
    let rank = |p: &str| priority.iter().position(|x| x == p).unwrap_or(99);
    list.sort_by(|a, b| b.free.cmp(&a.free).then_with(|| rank(&a.provider).cmp(&rank(&b.provider)))
        .then_with(|| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase())).then_with(|| a.id.cmp(&b.id)));
}

pub async fn fetch_provider_catalog(provider: &str) -> anyhow::Result<Vec<ModelOption>> {
    use crate::config::{DEFAULT_DECIDER_MODEL, DEFAULT_OPENCODE_MODELS_URL, DEFAULT_OPENROUTER_MODELS_URL};
    if provider == "freellmapi" { return Ok(builtin_model_catalog_for("freellmapi")); }
    let url = if provider == "opencode" { DEFAULT_OPENCODE_MODELS_URL } else { DEFAULT_OPENROUTER_MODELS_URL };
    let mut out = if provider == "opencode" { Vec::new() } else { vec![opt(DEFAULT_DECIDER_MODEL, "PPLX Decider v1.3", "openrouter", "S1", true)] };
    out.extend(fetch_raw_models(crate::fs_util::shared_http(), url).await?.into_iter().map(|(id, name, caps, free)| {
        let c = caps.context_length;
        let ctx = if c >= 1_000_000 { format!("{}M", c / 1_000_000) } else if c >= 1000 { format!("{}K", c / 1000) } else { "-".into() };
        ModelOption { id, name, provider: provider.into(), context_label: ctx, free }
    }));
    sort_catalog(&mut out, &[provider.to_string()]);
    Ok(out)
}
pub async fn fetch_catalogs_for_providers(providers: &[String]) -> Vec<ModelOption> {
    let res = futures::future::join_all(providers.iter().map(|p| async move {
        match fetch_provider_catalog(p).await { Ok(l) if !l.is_empty() => (true, l), _ => (false, builtin_model_catalog_for(p)) }
    })).await;
    if !res.iter().any(|(live, _)| *live) { return Vec::new(); }
    let mut merged: Vec<_> = res.into_iter().flat_map(|(_, l)| l).collect();
    sort_catalog(&mut merged, providers);
    merged
}
