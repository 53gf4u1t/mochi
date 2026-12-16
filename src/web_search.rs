use crate::{
    config::UserSettings,
    exa::{EXA_EXCLUSIVE_CATEGORIES, EXA_SEARCH_URL, normalize_exa_category, rustxng_exa_overlay, search_exa},
    firecrawl::{FIRECRAWL_SEARCH_URL, FirecrawlSearchOptions, search_firecrawl},
    setup::resources_dir,
    tinyfish::{TINYFISH_SEARCH_URL, TinySearchOptions, search_tinyfish},
};
use anyhow::{Context, Result, anyhow};
use serde::{Deserialize, Serialize};
use std::{collections::HashSet, fs, path::{Path, PathBuf}, process::Stdio, sync::{Arc, Mutex}, time::{Duration, Instant}};
use tokio::{net::TcpStream, process::{Child, Command}, sync::Semaphore};

pub const VALID_CATEGORIES: [&str; 10] = [
    "general", "it", "science", "news", "images", "videos", "music", "files", "social media", "maps",
];
const MAX_CACHE_ENTRIES: usize = 128;
const CACHE_TTL: Duration = Duration::from_secs(15 * 60);

pub fn rustxng_bin_path(data_dir: &Path) -> PathBuf { resources_dir(data_dir).join("bin").join(if cfg!(windows) { "rustxng.exe" } else { "rustxng" }) }
pub fn rustxng_config_path(data_dir: &Path) -> PathBuf { resources_dir(data_dir).join("rustxng").join("settings.toml") }

pub fn ensure_rustxng_config_with_exa(data_dir: &Path, port: u16, enable_exa: bool) -> Result<PathBuf> {
    let path = rustxng_config_path(data_dir); if let Some(p) = path.parent() { fs::create_dir_all(p)?; }
    let exa_block = rustxng_exa_overlay(enable_exa);
    fs::write(&path, format!("# Mochi managed RustXNG overlay (all 10 built-in categories, 3s per-engine timeout)\n[server]\nbind_address = \"127.0.0.1\"\nport = {port}\n\n[search]\nformats = [\"json\"]\n\n[outgoing]\nrequest_timeout = 3.0\nmax_request_timeout = 4.5\npool_connections = 32\npool_maxsize = 8\n{exa_block}"))?;
    Ok(path)
}
pub fn ensure_rustxng_config(data_dir: &Path, port: u16) -> Result<PathBuf> {
    let has_exa = UserSettings::load_from(UserSettings::config_file_path()).ok().and_then(|s| s.resolve_exa_api_key()).is_some();
    ensure_rustxng_config_with_exa(data_dir, port, has_exa)
}

pub const RUSTXNG_REPO_URL: &str = "https://github.com/kuboes/RustXNG.git";

pub fn install_rustxng(data_dir: &Path, port: u16, on_step: &mut dyn FnMut(&str)) -> Result<PathBuf> {
    let cfg_path = ensure_rustxng_config(data_dir, port)?;
    if let Some(bin) = find_rustxng_binary(data_dir) { verify_rustxng_config(&bin, &cfg_path)?; return Ok(bin); }
    on_step("Building RustXNG metasearch engine via cargo...");
    let root = resources_dir(data_dir); fs::create_dir_all(&root)?;
    let mut cmd = std::process::Command::new("cargo");
    cmd.args(["install", "--color", "never", "--git", RUSTXNG_REPO_URL, "--locked", "--root"]).arg(&root).arg("rustxng");
    crate::setup::run_command_streaming(&mut cmd, "cargo install rustxng", on_step)?;
    let bin = find_rustxng_binary(data_dir).ok_or_else(|| anyhow!("rustxng binary missing after install"))?;
    verify_rustxng_config(&bin, &cfg_path)?; Ok(bin)
}

fn verify_rustxng_config(bin: &Path, cfg_path: &Path) -> Result<()> {
    let out = std::process::Command::new(bin).arg("--config").arg(cfg_path).arg("--check-config").output().with_context(|| format!("verify RustXNG config via {}", bin.display()))?;
    if !out.status.success() { return Err(anyhow!("rustxng --check-config failed: {}", String::from_utf8_lossy(&out.stderr).trim())); }
    Ok(())
}

pub fn find_rustxng_binary(data_dir: &Path) -> Option<PathBuf> {
    let managed = rustxng_bin_path(data_dir);
    if managed.is_file() { return Some(managed); }
    which::which("rustxng").ok()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchHit {
    pub title: String, pub url: String, pub snippet: String, pub engine: String,
}

#[derive(Debug, Clone)]
pub struct SearchResponse {
    pub query: String, pub category: String, pub hits: Vec<SearchHit>, pub knowledge_graph: Option<String>, pub cached: bool,
}

#[derive(Debug, Clone, Default)]
pub struct SearchOptions<'a> {
    pub category: Option<&'a str>,
    pub limit: usize,
    pub fresh: bool,
    pub location: Option<&'a str>,
    pub language: Option<&'a str>,
    pub page: Option<usize>,
}

impl SearchResponse {
    pub fn format_compact(&self) -> String {
        use std::fmt::Write as _;
        if self.hits.is_empty() && self.knowledge_graph.is_none() {
            return format!("No results for \"{}\" (category={}).", self.query, self.category);
        }
        let tag = if self.cached { " [cached]" } else { "" };
        let mut out = format!("Search \"{}\" ({}){tag} — {} results:\n", self.query, self.category, self.hits.len());
        if let Some(kg) = &self.knowledge_graph {
            let _ = writeln!(out, "Knowledge Graph: {kg}\n");
        }
        for (i, h) in self.hits.iter().enumerate() {
            let _ = writeln!(out, "{}. {} [{}]\n   {}\n   {}", i + 1, h.title, h.engine, h.url, h.snippet);
        }
        out
    }
}

/// O(1) bounded TTL-LRU cache backed by `hashlink::LruCache`.
pub struct BoundedLru<K, V> {
    ttl: Duration,
    inner: hashlink::LruCache<K, (V, Instant)>,
}

impl<K: Eq + std::hash::Hash, V: Clone> BoundedLru<K, V> {
    pub fn new(cap: usize, ttl: Duration) -> Self {
        Self { ttl, inner: hashlink::LruCache::new(cap.max(1)) }
    }
    pub fn get(&mut self, key: &K) -> Option<V> {
        let now = Instant::now();
        if let Some((val, ts)) = self.inner.get(key) {
            if now.duration_since(*ts) < self.ttl {
                return Some(val.clone());
            }
            self.inner.remove(key);
        }
        None
    }
    pub fn put(&mut self, key: K, val: V) {
        self.inner.insert(key, (val, Instant::now()));
    }
    pub fn len(&self) -> usize { self.inner.len() }
    pub fn is_empty(&self) -> bool { self.inner.is_empty() }
}

struct DaemonState { child: Option<Child> }

type CachedSearch = (Vec<SearchHit>, Option<String>);

/// Unified web search client: Exa (semantic/entity/fresh) + TinyFish (free primary SERP) + Firecrawl v2 + FreeLLMApi + opt-in lazy RustXNG.
pub struct RustXngClient {
    data_dir: PathBuf, port: u16, external_url: Option<String>,
    exa_api_key: Option<String>, exa_url: String,
    tinyfish_api_key: Option<String>, tinyfish_url: String,
    firecrawl_enabled: bool, firecrawl_api_key: Option<String>, firecrawl_url: String,
    freellmapi_api_key: Option<String>, freellmapi_search_url: String,
    rustxng_enabled: bool,
    http: reqwest::Client,
    daemon: tokio::sync::Mutex<DaemonState>, cache: Mutex<BoundedLru<(String, String), CachedSearch>>,
    inflight: Arc<Semaphore>, next_slot: tokio::sync::Mutex<Instant>,
    cache_hits: std::sync::atomic::AtomicUsize, total_queries: std::sync::atomic::AtomicUsize,
}

impl RustXngClient {
    pub fn new(data_dir: PathBuf, port: u16, external_url: Option<String>) -> Self {
        let http = crate::fs_util::shared_http().clone();
        let settings = UserSettings::load_from(UserSettings::config_file_path()).ok();
        let exa_api_key = settings.as_ref().filter(|s| s.is_exa_active()).and_then(|s| s.resolve_exa_api_key());
        let tinyfish_api_key = settings.as_ref().filter(|s| s.is_tinyfish_active()).and_then(|s| s.resolve_tinyfish_api_key());
        let firecrawl_enabled = settings.as_ref().is_some_and(UserSettings::is_firecrawl_active);
        let firecrawl_api_key = settings.as_ref().and_then(UserSettings::resolve_firecrawl_api_key);
        let freellmapi_api_key = settings.as_ref().filter(|s| s.is_freellmapi_search_active()).and_then(|s| s.api_key_for("freellmapi"));
        let freellmapi_search_url = settings
            .as_ref()
            .map(UserSettings::freellmapi_search_endpoint)
            .unwrap_or_else(|| format!("{}/v1/search", crate::config::DEFAULT_FREELLMAPI_URL));
        let rustxng_enabled = settings.as_ref().is_some_and(|s| s.rustxng_enabled);
        Self {
            data_dir, port, external_url: external_url.filter(|u| !u.trim().is_empty()),
            exa_api_key, exa_url: EXA_SEARCH_URL.into(),
            tinyfish_api_key, tinyfish_url: TINYFISH_SEARCH_URL.into(),
            firecrawl_enabled, firecrawl_api_key, firecrawl_url: FIRECRAWL_SEARCH_URL.into(),
            freellmapi_api_key, freellmapi_search_url,
            rustxng_enabled, http,
            daemon: tokio::sync::Mutex::new(DaemonState { child: None }),
            cache: Mutex::new(BoundedLru::new(MAX_CACHE_ENTRIES, CACHE_TTL)),
            inflight: Arc::new(Semaphore::new(2)), next_slot: tokio::sync::Mutex::new(Instant::now()),
            cache_hits: Default::default(), total_queries: Default::default(),
        }
    }
    pub fn with_exa(mut self, api_key: Option<String>, endpoint: Option<String>) -> Self {
        self.exa_api_key = api_key.filter(|s| !s.trim().is_empty());
        if let Some(ep) = endpoint { self.exa_url = ep; }
        self
    }
    pub fn with_tinyfish(mut self, api_key: Option<String>, endpoint: Option<String>) -> Self {
        self.tinyfish_api_key = api_key.filter(|s| !s.trim().is_empty());
        if let Some(ep) = endpoint { self.tinyfish_url = ep; }
        self
    }
    pub fn with_firecrawl(mut self, enabled: bool, api_key: Option<String>, endpoint: Option<String>) -> Self {
        self.firecrawl_enabled = enabled;
        self.firecrawl_api_key = api_key.filter(|s| !s.trim().is_empty());
        if let Some(ep) = endpoint { self.firecrawl_url = ep; }
        self
    }
    pub fn with_freellmapi(mut self, api_key: Option<String>, endpoint: Option<String>) -> Self {
        self.freellmapi_api_key = api_key.filter(|s| !s.trim().is_empty());
        if let Some(ep) = endpoint { self.freellmapi_search_url = ep; }
        self
    }
    pub fn with_rustxng_enabled(mut self, enabled: bool) -> Self {
        self.rustxng_enabled = enabled;
        self
    }

    pub fn base_url(&self) -> String {
        self.external_url.clone().unwrap_or_else(|| format!("http://127.0.0.1:{}", self.port)).trim_end_matches('/').to_string()
    }

    pub fn stats(&self) -> (usize, usize, usize) {
        let len = self.cache.lock().map(|c| c.len()).unwrap_or(0);
        (self.total_queries.load(std::sync::atomic::Ordering::Relaxed), self.cache_hits.load(std::sync::atomic::Ordering::Relaxed), len)
    }

    async fn ensure_daemon(&self) -> Result<()> {
        if self.external_url.is_some() { return Ok(()); }
        if !self.rustxng_enabled {
            return Err(anyhow!("RustXNG is disabled. Enable TinyFish (free), Firecrawl, Exa, or RustXNG in `mochi setup` -> Search."));
        }
        let mut st = self.daemon.lock().await;
        if let Some(child) = &mut st.child && child.try_wait()?.is_none() { return Ok(()); }
        let addr = format!("127.0.0.1:{}", self.port);
        if TcpStream::connect(&addr).await.is_ok() { return Ok(()); }
        let bin = match find_rustxng_binary(&self.data_dir) {
            Some(b) => b,
            None => {
                // Lazy opt-in install when user enabled RustXNG without pre-installing in Runtime
                let (dd, port) = (self.data_dir.clone(), self.port);
                tokio::task::spawn_blocking(move || install_rustxng(&dd, port, &mut |_| {}))
                    .await.context("RustXNG lazy install join")??
            }
        };
        let cfg_path = ensure_rustxng_config_with_exa(&self.data_dir, self.port, self.exa_api_key.is_some())?;
        let mut cmd = Command::new(&bin);
        cmd.args(["--bind", "127.0.0.1", "--port", &self.port.to_string(), "--config"])
            .arg(&cfg_path).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).kill_on_drop(true);
        if let Some(k) = &self.exa_api_key { cmd.env("EXA_API_KEY", k); }
        st.child = Some(cmd.spawn().with_context(|| format!("spawn {}", bin.display()))?);
        for _ in 0..30 {
            if TcpStream::connect(&addr).await.is_ok() { return Ok(()); }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        Err(anyhow!("RustXNG failed to bind {addr} within 3s"))
    }

    async fn acquire_rate_slot(&self) {
        let wait = {
            let mut next = self.next_slot.lock().await;
            let now = Instant::now();
            let target = (*next).max(now);
            *next = target + Duration::from_millis(1200);
            target.saturating_duration_since(now)
        };
        if !wait.is_zero() { tokio::time::sleep(wait).await; }
    }

    pub async fn search(&self, query: &str, category: Option<&str>, limit: usize) -> Result<SearchResponse> {
        self.search_with_options(query, category, limit, false).await
    }

    pub async fn search_with_options(&self, query: &str, category: Option<&str>, limit: usize, fresh: bool) -> Result<SearchResponse> {
        self.search_full(query, SearchOptions { category, limit, fresh, ..Default::default() }).await
    }

    pub async fn search_full(&self, query: &str, opts: SearchOptions<'_>) -> Result<SearchResponse> {
        let q = query.trim();
        if q.is_empty() { return Err(anyhow!("search query cannot be empty")); }
        let limit = if opts.limit == 0 { 8 } else { opts.limit };
        let fresh = opts.fresh;
        let exa_cat = normalize_exa_category(opts.category);
        let is_exa_only = exa_cat.is_some_and(|c| EXA_EXCLUSIVE_CATEGORIES.contains(&c));
        let rustxng_cat = if is_exa_only { if exa_cat == Some("research paper") { "science" } else { "general" } } else { normalize_category(opts.category)? };
        let label = exa_cat.filter(|_| is_exa_only || fresh).unwrap_or(rustxng_cat);
        self.total_queries.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let key = (q.to_ascii_lowercase(), format!("{label}:{fresh}:{}:{}:{}", opts.location.unwrap_or(""), opts.language.unwrap_or(""), opts.page.unwrap_or(0)));
        if !fresh && let Some((hits, kg)) = self.cache.lock().unwrap().get(&key) {
            self.cache_hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Ok(SearchResponse { query: q.into(), category: label.into(), hits: hits.into_iter().take(limit.clamp(1, 10)).collect(), knowledge_graph: kg, cached: true });
        }
        // 1. Exa `/search` on `fresh=true` (`auto` + `maxAgeHours=0`) or Exa-exclusive semantic/entity category.
        if (fresh || is_exa_only) && let Some(exa_key) = &self.exa_api_key {
            let _permit = self.inflight.acquire().await.map_err(|_| anyhow!("limiter closed"))?;
            self.acquire_rate_slot().await;
            let hits = search_exa(&self.http, &self.exa_url, exa_key, q, limit.clamp(1, 10), fresh, exa_cat).await?;
            if !fresh { self.cache.lock().unwrap().put(key, (hits.clone(), None)); }
            return Ok(SearchResponse { query: q.into(), category: label.into(), hits, knowledge_graph: None, cached: false });
        }
        // 2. TinyFish Search first when configured (free 12k/day, fast Chromium SERP, news/research_paper verticals, location/language/page, knowledge_graph).
        if let Some(tf_key) = &self.tinyfish_api_key {
            let _permit = self.inflight.acquire().await.map_err(|_| anyhow!("limiter closed"))?;
            self.acquire_rate_slot().await;
            let domain_type = match label {
                "news" => Some("news"),
                "research paper" | "science" => Some("research_paper"),
                _ => Some("web"),
            };
            let tf_opts = TinySearchOptions { domain_type, location: opts.location, language: opts.language, page: opts.page, limit: limit.clamp(1, 10) };
            match search_tinyfish(&self.http, &self.tinyfish_url, tf_key, q, &tf_opts).await {
                Ok(res) => {
                    if !fresh { self.cache.lock().unwrap().put(key, (res.hits.clone(), res.knowledge_graph.clone())); }
                    return Ok(SearchResponse { query: q.into(), category: label.into(), hits: res.hits, knowledge_graph: res.knowledge_graph, cached: false });
                }
                Err(tf_err) => {
                    if !self.firecrawl_enabled && self.freellmapi_api_key.is_none() && !self.rustxng_enabled && self.external_url.is_none() {
                        if let Some(exa_key) = &self.exa_api_key {
                            let hits = search_exa(&self.http, &self.exa_url, exa_key, q, limit.clamp(1, 10), fresh, exa_cat).await?;
                            if !fresh { self.cache.lock().unwrap().put(key, (hits.clone(), None)); }
                            return Ok(SearchResponse { query: q.into(), category: label.into(), hits, knowledge_graph: None, cached: false });
                        }
                        return Err(tf_err);
                    }
                }
            }
        }
        // 3. Firecrawl v2 Search (`POST /v2/search`, supports keyed and keyless tiers).
        if self.firecrawl_enabled {
            let _permit = self.inflight.acquire().await.map_err(|_| anyhow!("limiter closed"))?;
            self.acquire_rate_slot().await;
            let srcs: &[&str] = if label == "news" { &["news"] } else { &["web"] };
            let fc_opts = FirecrawlSearchOptions {
                sources: Some(srcs),
                tbs: fresh.then_some("qdr:w"),
                location: opts.location,
                country: None,
                limit: limit.clamp(1, 10),
            };
            match search_firecrawl(&self.http, &self.firecrawl_url, self.firecrawl_api_key.as_deref(), q, &fc_opts).await {
                Ok(hits) => {
                    if !fresh { self.cache.lock().unwrap().put(key, (hits.clone(), None)); }
                    return Ok(SearchResponse { query: q.into(), category: label.into(), hits, knowledge_graph: None, cached: false });
                }
                Err(fc_err) => {
                    if self.freellmapi_api_key.is_none() && !self.rustxng_enabled && self.external_url.is_none() && self.exa_api_key.is_none() {
                        return Err(fc_err);
                    }
                }
            }
        }
        // 4. FreeLLMApi unified gateway search (`POST /v1/search`) when authenticated & enabled.
        if let Some(fl_key) = &self.freellmapi_api_key {
            let _permit = self.inflight.acquire().await.map_err(|_| anyhow!("limiter closed"))?;
            self.acquire_rate_slot().await;
            match search_freellmapi(&self.http, &self.freellmapi_search_url, fl_key, q, limit.clamp(1, 10)).await {
                Ok(hits) => {
                    if !fresh { self.cache.lock().unwrap().put(key, (hits.clone(), None)); }
                    return Ok(SearchResponse { query: q.into(), category: label.into(), hits, knowledge_graph: None, cached: false });
                }
                Err(fl_err) => {
                    if !self.rustxng_enabled && self.external_url.is_none() && self.exa_api_key.is_none() {
                        return Err(fl_err);
                    }
                }
            }
        }
        // 4. Local opt-in RustXNG (if enabled or external `web_search_url` configured).
        if self.rustxng_enabled || self.external_url.is_some() {
            self.ensure_daemon().await?;
            let _permit = self.inflight.acquire().await.map_err(|_| anyhow!("limiter closed"))?;
            self.acquire_rate_slot().await;
            let max_s = limit.clamp(1, 8).to_string();
            let req_url = reqwest::Url::parse_with_params(&format!("{}/search", self.base_url()), &[("q", q), ("format", "json"), ("categories", rustxng_cat), ("max_results", max_s.as_str())])?;
            let resp = self.http.get(req_url.clone()).send().await.with_context(|| format!("RustXNG request to {req_url}"))?;
            if !resp.status().is_success() { return Err(anyhow!("RustXNG HTTP {}", resp.status())); }
            let raw: serde_json::Value = resp.json().await.context("parse RustXNG JSON")?;
            let hits = parse_and_dedupe_hits(&raw, 8);
            if !fresh { self.cache.lock().unwrap().put(key, (hits.clone(), None)); }
            return Ok(SearchResponse { query: q.into(), category: rustxng_cat.into(), hits: hits.into_iter().take(limit.clamp(1, 8)).collect(), knowledge_graph: None, cached: false });
        }
        // 4. Exa `lite` fallback when only Exa is configured.
        if let Some(exa_key) = &self.exa_api_key {
            let _permit = self.inflight.acquire().await.map_err(|_| anyhow!("limiter closed"))?;
            self.acquire_rate_slot().await;
            let hits = search_exa(&self.http, &self.exa_url, exa_key, q, limit.clamp(1, 10), fresh, exa_cat).await?;
            if !fresh { self.cache.lock().unwrap().put(key, (hits.clone(), None)); }
            return Ok(SearchResponse { query: q.into(), category: label.into(), hits, knowledge_graph: None, cached: false });
        }
        Err(anyhow!("No web search engine enabled. Run `mochi setup` -> Search to enable TinyFish (free), Firecrawl, Exa, FreeLLMApi, or local RustXNG."))
    }
}

async fn search_freellmapi(
    http: &reqwest::Client,
    endpoint: &str,
    api_key: &str,
    query: &str,
    max_results: usize,
) -> Result<Vec<SearchHit>> {
    let resp = http
        .post(endpoint)
        .header("Authorization", format!("Bearer {api_key}"))
        .json(&serde_json::json!({ "query": query, "max_results": max_results }))
        .send()
        .await
        .with_context(|| format!("FreeLLMApi search request to {endpoint}"))?;
    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(anyhow!("FreeLLMApi search HTTP {status}: {}", body.chars().take(200).collect::<String>()));
    }
    let raw: serde_json::Value = resp.json().await.context("parse FreeLLMApi search JSON")?;
    let default_engine = raw
        .get("engine")
        .or_else(|| raw.get("provider"))
        .and_then(|v| v.as_str())
        .unwrap_or("freellmapi")
        .to_string();
    let mut hits = parse_and_dedupe_hits(&raw, max_results);
    for h in &mut hits {
        if h.engine == "web" {
            h.engine = format!("freellmapi:{default_engine}");
        }
    }
    Ok(hits)
}

pub fn normalize_category(category: Option<&str>) -> Result<&'static str> {
    let raw = category.unwrap_or("general").trim().to_ascii_lowercase();
    if raw.is_empty() { return Ok("general"); }
    VALID_CATEGORIES.iter().copied().find(|&c| c == raw)
        .ok_or_else(|| anyhow!("unknown category '{raw}' (valid: {})", VALID_CATEGORIES.join(", ")))
}

fn parse_and_dedupe_hits(raw: &serde_json::Value, max: usize) -> Vec<SearchHit> {
    let mut seen = HashSet::new();
    let mut out = Vec::with_capacity(max);
    let Some(arr) = raw.get("results").and_then(|v| v.as_array()) else { return out; };
    for item in arr {
        let Some(raw_url) = item.get("url").and_then(|v| v.as_str()) else { continue; };
        let url = strip_tracking_params(raw_url);
        let dedupe_key = url.trim_end_matches('/').to_ascii_lowercase();
        if !seen.insert(dedupe_key) { continue; }
        let title = item.get("title").and_then(|v| v.as_str()).unwrap_or("(untitled)").trim().to_string();
        let snippet: String = item.get("content").or_else(|| item.get("snippet")).and_then(|v| v.as_str()).unwrap_or("")
            .split_whitespace().collect::<Vec<_>>().join(" ").chars().take(240).collect();
        let engine = item.get("engine").and_then(|v| v.as_str()).unwrap_or("web").to_string();
        out.push(SearchHit { title, url, snippet, engine });
        if out.len() >= max { break; }
    }
    out
}

pub fn strip_tracking_params(raw: &str) -> String {
    let Ok(mut u) = reqwest::Url::parse(raw) else { return raw.to_string(); };
    let kept: Vec<(String, String)> = u.query_pairs()
        .filter(|(k, _)| { let kl = k.to_ascii_lowercase(); !kl.starts_with("utm_") && !matches!(kl.as_str(), "fbclid" | "gclid" | "ref" | "mc_cid" | "mc_eid") })
        .map(|(k, v)| (k.into_owned(), v.into_owned())).collect();
    if kept.is_empty() { u.set_query(None); } else { u.query_pairs_mut().clear().extend_pairs(kept); }
    u.to_string()
}
