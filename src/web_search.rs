use crate::{
    config::{DEFAULT_FREELLMAPI_URL, UserSettings},
    exa::{EXA_EXCLUSIVE_CATEGORIES, EXA_SEARCH_URL, normalize_exa_category, rustxng_exa_overlay, search_exa},
    firecrawl::{FIRECRAWL_SEARCH_URL, FirecrawlSearchOptions, search_firecrawl},
    setup::resources_dir,
    tinyfish::{TINYFISH_SEARCH_URL, TinySearchOptions, search_tinyfish},
};
use anyhow::{Context, Result, anyhow};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::{collections::HashSet, fs, path::{Path, PathBuf}, process::Stdio, sync::{Arc, atomic::{AtomicUsize, Ordering}}, time::{Duration, Instant}};
use tokio::{net::TcpStream, process::{Child, Command}, sync::Semaphore};

pub const VALID_CATEGORIES: [&str; 10] = ["general", "it", "science", "news", "images", "videos", "music", "files", "social media", "maps"];
pub const RUSTXNG_REPO_URL: &str = "https://github.com/kuboes/RustXNG.git";
const MAX_CACHE_ENTRIES: usize = 128;
const CACHE_TTL: Duration = Duration::from_secs(15 * 60);

pub fn rustxng_bin_path(data_dir: &Path) -> PathBuf { resources_dir(data_dir).join("bin").join(if cfg!(windows) { "rustxng.exe" } else { "rustxng" }) }
pub fn rustxng_config_path(data_dir: &Path) -> PathBuf { resources_dir(data_dir).join("rustxng").join("settings.toml") }

pub fn ensure_rustxng_config_with_exa(data_dir: &Path, port: u16, enable_exa: bool) -> Result<PathBuf> {
    let path = rustxng_config_path(data_dir);
    if let Some(p) = path.parent() { fs::create_dir_all(p)?; }
    let exa_block = rustxng_exa_overlay(enable_exa);
    fs::write(&path, format!("# Mochi managed RustXNG overlay (all 10 built-in categories, 3s per-engine timeout)\n[server]\nbind_address = \"127.0.0.1\"\nport = {port}\n\n[search]\nformats = [\"json\"]\n\n[outgoing]\nrequest_timeout = 3.0\nmax_request_timeout = 4.5\npool_connections = 32\npool_maxsize = 8\n{exa_block}"))?;
    Ok(path)
}

pub fn ensure_rustxng_config(data_dir: &Path, port: u16) -> Result<PathBuf> {
    let has_exa = UserSettings::load_from(UserSettings::config_file_path()).ok().and_then(|s| s.resolve_exa_api_key()).is_some();
    ensure_rustxng_config_with_exa(data_dir, port, has_exa)
}

pub fn install_rustxng(data_dir: &Path, port: u16, on_step: &mut dyn FnMut(&str)) -> Result<PathBuf> {
    let cfg_path = ensure_rustxng_config(data_dir, port)?;
    if let Some(bin) = find_rustxng_binary(data_dir) { verify_rustxng_config(&bin, &cfg_path)?; return Ok(bin); }
    on_step("Building RustXNG metasearch engine via cargo...");
    let root = resources_dir(data_dir);
    fs::create_dir_all(&root)?;
    let mut cmd = std::process::Command::new("cargo");
    cmd.args(["install", "--color", "never", "--git", RUSTXNG_REPO_URL, "--locked", "--root"]).arg(&root).arg("rustxng");
    crate::setup::run_command_streaming(&mut cmd, "cargo install rustxng", on_step)?;
    let bin = find_rustxng_binary(data_dir).ok_or_else(|| anyhow!("rustxng binary missing after install"))?;
    verify_rustxng_config(&bin, &cfg_path)?;
    Ok(bin)
}

fn verify_rustxng_config(bin: &Path, cfg_path: &Path) -> Result<()> {
    let out = std::process::Command::new(bin).arg("--config").arg(cfg_path).arg("--check-config").output().with_context(|| format!("verify RustXNG config via {}", bin.display()))?;
    if !out.status.success() { return Err(anyhow!("rustxng --check-config failed: {}", String::from_utf8_lossy(&out.stderr).trim())); }
    Ok(())
}

pub fn find_rustxng_binary(data_dir: &Path) -> Option<PathBuf> {
    let managed = rustxng_bin_path(data_dir);
    if managed.is_file() { Some(managed) } else { which::which("rustxng").ok() }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchHit { pub title: String, pub url: String, pub snippet: String, pub engine: String }

#[derive(Debug, Clone)]
pub struct SearchResponse { pub query: String, pub category: String, pub hits: Vec<SearchHit>, pub knowledge_graph: Option<String>, pub cached: bool }

#[derive(Debug, Clone, Default)]
pub struct SearchOptions<'a> { pub category: Option<&'a str>, pub limit: usize, pub fresh: bool, pub location: Option<&'a str>, pub language: Option<&'a str>, pub page: Option<usize> }

impl SearchResponse {
    pub fn format_compact(&self) -> String {
        use std::fmt::Write as _;
        if self.hits.is_empty() && self.knowledge_graph.is_none() { return format!("No results for \"{}\" (category={}).", self.query, self.category); }
        let tag = if self.cached { " [cached]" } else { "" };
        let mut out = format!("Search \"{}\" ({}){tag} — {} results:\n", self.query, self.category, self.hits.len());
        if let Some(kg) = &self.knowledge_graph { let _ = writeln!(out, "Knowledge Graph: {kg}\n"); }
        for (i, h) in self.hits.iter().enumerate() { let _ = writeln!(out, "{}. {} [{}]\n   {}\n   {}", i + 1, h.title, h.engine, h.url, h.snippet); }
        out
    }
}

pub struct BoundedLru<K, V> { ttl: Duration, inner: hashlink::LruCache<K, (V, Instant)> }

impl<K: Eq + std::hash::Hash, V: Clone> BoundedLru<K, V> {
    pub fn new(cap: usize, ttl: Duration) -> Self { Self { ttl, inner: hashlink::LruCache::new(cap.max(1)) } }
    pub fn get(&mut self, key: &K) -> Option<V> {
        let now = Instant::now();
        if let Some((val, ts)) = self.inner.get(key) {
            if now.duration_since(*ts) < self.ttl { return Some(val.clone()); }
            self.inner.remove(key);
        }
        None
    }
    pub fn put(&mut self, key: K, val: V) { self.inner.insert(key, (val, Instant::now())); }
    pub fn len(&self) -> usize { self.inner.len() }
    pub fn is_empty(&self) -> bool { self.inner.is_empty() }
}

type CachedSearch = (Vec<SearchHit>, Option<String>);

pub struct RustXngClient {
    data_dir: PathBuf, port: u16, external_url: Option<String>,
    exa_api_key: Option<String>, exa_url: String,
    tinyfish_api_key: Option<String>, tinyfish_url: String,
    firecrawl_enabled: bool, firecrawl_api_key: Option<String>, firecrawl_url: String,
    freellmapi_api_key: Option<String>, freellmapi_search_url: String,
    rustxng_enabled: bool, http: reqwest::Client,
    daemon: tokio::sync::Mutex<Option<Child>>, cache: Mutex<BoundedLru<(String, String), CachedSearch>>,
    inflight: Arc<Semaphore>, next_slot: tokio::sync::Mutex<Instant>,
    cache_hits: AtomicUsize, total_queries: AtomicUsize,
}

impl RustXngClient {
    pub fn new(data_dir: PathBuf, port: u16, external_url: Option<String>) -> Self {
        let s = UserSettings::load_from(UserSettings::config_file_path()).ok();
        Self {
            data_dir, port, external_url: external_url.filter(|u| !u.trim().is_empty()),
            exa_api_key: s.as_ref().filter(|x| x.is_exa_active()).and_then(|x| x.resolve_exa_api_key()), exa_url: EXA_SEARCH_URL.into(),
            tinyfish_api_key: s.as_ref().filter(|x| x.is_tinyfish_active()).and_then(|x| x.resolve_tinyfish_api_key()), tinyfish_url: TINYFISH_SEARCH_URL.into(),
            firecrawl_enabled: s.as_ref().is_some_and(UserSettings::is_firecrawl_active), firecrawl_api_key: s.as_ref().and_then(UserSettings::resolve_firecrawl_api_key), firecrawl_url: FIRECRAWL_SEARCH_URL.into(),
            freellmapi_api_key: s.as_ref().filter(|x| x.is_freellmapi_search_active()).and_then(|x| x.api_key_for("freellmapi")),
            freellmapi_search_url: s.as_ref().map(UserSettings::freellmapi_search_endpoint).unwrap_or_else(|| format!("{DEFAULT_FREELLMAPI_URL}/v1/search")),
            rustxng_enabled: s.as_ref().is_some_and(|x| x.rustxng_enabled),
            http: crate::fs_util::shared_http().clone(), daemon: tokio::sync::Mutex::new(None),
            cache: Mutex::new(BoundedLru::new(MAX_CACHE_ENTRIES, CACHE_TTL)),
            inflight: Arc::new(Semaphore::new(2)), next_slot: tokio::sync::Mutex::new(Instant::now()),
            cache_hits: AtomicUsize::new(0), total_queries: AtomicUsize::new(0),
        }
    }
    pub fn with_exa(mut self, api_key: Option<String>, endpoint: Option<String>) -> Self { self.exa_api_key = api_key.filter(|s| !s.trim().is_empty()); if let Some(ep) = endpoint { self.exa_url = ep; } self }
    pub fn with_tinyfish(mut self, api_key: Option<String>, endpoint: Option<String>) -> Self { self.tinyfish_api_key = api_key.filter(|s| !s.trim().is_empty()); if let Some(ep) = endpoint { self.tinyfish_url = ep; } self }
    pub fn with_firecrawl(mut self, enabled: bool, api_key: Option<String>, endpoint: Option<String>) -> Self { self.firecrawl_enabled = enabled; self.firecrawl_api_key = api_key.filter(|s| !s.trim().is_empty()); if let Some(ep) = endpoint { self.firecrawl_url = ep; } self }
    pub fn with_freellmapi(mut self, api_key: Option<String>, endpoint: Option<String>) -> Self { self.freellmapi_api_key = api_key.filter(|s| !s.trim().is_empty()); if let Some(ep) = endpoint { self.freellmapi_search_url = ep; } self }
    pub fn with_rustxng_enabled(mut self, enabled: bool) -> Self { self.rustxng_enabled = enabled; self }
    pub fn base_url(&self) -> String { self.external_url.clone().unwrap_or_else(|| format!("http://127.0.0.1:{}", self.port)).trim_end_matches('/').to_string() }
    pub fn stats(&self) -> (usize, usize, usize) { (self.total_queries.load(Ordering::Relaxed), self.cache_hits.load(Ordering::Relaxed), self.cache.lock().len()) }

    async fn ensure_daemon(&self) -> Result<()> {
        if self.external_url.is_some() { return Ok(()); }
        if !self.rustxng_enabled { return Err(anyhow!("RustXNG is disabled. Enable TinyFish (free), Firecrawl, Exa, or RustXNG in `mochi setup` -> Search.")); }
        let mut child_slot = self.daemon.lock().await;
        if let Some(child) = child_slot.as_mut() && child.try_wait()?.is_none() { return Ok(()); }
        let addr = format!("127.0.0.1:{}", self.port);
        if TcpStream::connect(&addr).await.is_ok() { return Ok(()); }
        let bin = match find_rustxng_binary(&self.data_dir) {
            Some(b) => b,
            None => {
                let (dd, port) = (self.data_dir.clone(), self.port);
                tokio::task::spawn_blocking(move || install_rustxng(&dd, port, &mut |_| {})).await.context("RustXNG lazy install join")??
            }
        };
        let cfg_path = ensure_rustxng_config_with_exa(&self.data_dir, self.port, self.exa_api_key.is_some())?;
        let mut cmd = Command::new(&bin);
        cmd.args(["--bind", "127.0.0.1", "--port", &self.port.to_string(), "--config"]).arg(&cfg_path).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped()).kill_on_drop(true);
        #[cfg(unix)]
        cmd.process_group(0);
        if let Some(k) = &self.exa_api_key { cmd.env("EXA_API_KEY", k); }
        let mut child = cmd.spawn().with_context(|| format!("spawn {}", bin.display()))?;
        for _ in 0..30 {
            if TcpStream::connect(&addr).await.is_ok() { *child_slot = Some(child); return Ok(()); }
            if let Ok(Some(st)) = child.try_wait() {
                let mut err_buf = Vec::new();
                if let Some(err) = child.stderr.take() {
                    use tokio::io::AsyncReadExt as _;
                    let _ = err.take(4096).read_to_end(&mut err_buf).await;
                }
                return Err(anyhow!("RustXNG exited early ({st}): {}", String::from_utf8_lossy(&err_buf).trim()));
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        let _ = child.kill().await;
        let _ = child.wait().await;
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

    fn finish_search(&self, fresh: bool, key: (String, String), q: &str, category: &str, hits: Vec<SearchHit>, knowledge_graph: Option<String>) -> SearchResponse {
        if !fresh { self.cache.lock().put(key, (hits.clone(), knowledge_graph.clone())); }
        SearchResponse { query: q.into(), category: category.into(), hits, knowledge_graph, cached: false }
    }

    pub async fn search(&self, query: &str, category: Option<&str>, limit: usize) -> Result<SearchResponse> { self.search_with_options(query, category, limit, false).await }
    pub async fn search_with_options(&self, query: &str, category: Option<&str>, limit: usize, fresh: bool) -> Result<SearchResponse> {
        self.search_full(query, SearchOptions { category, limit, fresh, ..Default::default() }).await
    }

    pub async fn search_full(&self, query: &str, opts: SearchOptions<'_>) -> Result<SearchResponse> {
        let q = query.trim();
        if q.is_empty() { return Err(anyhow!("search query cannot be empty")); }
        let (limit, fresh) = (if opts.limit == 0 { 8 } else { opts.limit }.clamp(1, 10), opts.fresh);
        fn clean(s: Option<&str>) -> Option<&str> { s.map(str::trim).filter(|v| !v.is_empty() && !matches!(v.to_ascii_lowercase().as_str(), "none" | "null" | "nil" | "n/a" | "default" | "auto")) }
        let (category, location, language) = (clean(opts.category), clean(opts.location), clean(opts.language));
        let exa_cat = normalize_exa_category(category);
        let is_exa_only = exa_cat.is_some_and(|c| EXA_EXCLUSIVE_CATEGORIES.contains(&c));
        let rustxng_cat = if is_exa_only { if exa_cat == Some("research paper") { "science" } else { "general" } } else { normalize_category(category)? };
        let label = exa_cat.filter(|_| is_exa_only || fresh).unwrap_or(rustxng_cat);
        self.total_queries.fetch_add(1, Ordering::Relaxed);
        let key = (q.to_ascii_lowercase(), format!("{label}:{fresh}:{}:{}:{}", location.unwrap_or(""), language.unwrap_or(""), opts.page.unwrap_or(0)));
        if !fresh && let Some((hits, kg)) = self.cache.lock().get(&key) {
            self.cache_hits.fetch_add(1, Ordering::Relaxed);
            return Ok(SearchResponse { query: q.into(), category: label.into(), hits: hits.into_iter().take(limit).collect(), knowledge_graph: kg, cached: true });
        }
        if (fresh || is_exa_only) && let Some(exa_key) = &self.exa_api_key {
            let _p = self.inflight.acquire().await.map_err(|_| anyhow!("limiter closed"))?;
            self.acquire_rate_slot().await;
            let hits = search_exa(&self.http, &self.exa_url, exa_key, q, limit, fresh, exa_cat).await?;
            return Ok(self.finish_search(fresh, key, q, label, hits, None));
        }
        let mut last_err: Option<anyhow::Error> = None;
        if let Some(tf_key) = &self.tinyfish_api_key {
            let _p = self.inflight.acquire().await.map_err(|_| anyhow!("limiter closed"))?;
            self.acquire_rate_slot().await;
            let domain_type = match label { "news" => Some("news"), "research paper" | "science" => Some("research_paper"), _ => Some("web") };
            let tf_opts = TinySearchOptions { domain_type, location, language, page: opts.page, limit };
            match search_tinyfish(&self.http, &self.tinyfish_url, tf_key, q, &tf_opts).await {
                Ok(res) => return Ok(self.finish_search(fresh, key, q, label, res.hits, res.knowledge_graph)),
                Err(e) => last_err = Some(e),
            }
        }
        if self.firecrawl_enabled {
            let _p = self.inflight.acquire().await.map_err(|_| anyhow!("limiter closed"))?;
            self.acquire_rate_slot().await;
            let srcs: &[&str] = if label == "news" { &["news"] } else { &["web"] };
            let fc_opts = FirecrawlSearchOptions { sources: Some(srcs), tbs: fresh.then_some("qdr:w"), location, country: None, limit };
            match search_firecrawl(&self.http, &self.firecrawl_url, self.firecrawl_api_key.as_deref(), q, &fc_opts).await {
                Ok(hits) => return Ok(self.finish_search(fresh, key, q, label, hits, None)),
                Err(e) => last_err = Some(e),
            }
        }
        if let Some(fl_key) = &self.freellmapi_api_key {
            let _p = self.inflight.acquire().await.map_err(|_| anyhow!("limiter closed"))?;
            self.acquire_rate_slot().await;
            match search_freellmapi(&self.http, &self.freellmapi_search_url, fl_key, q, limit).await {
                Ok(hits) => return Ok(self.finish_search(fresh, key, q, label, hits, None)),
                Err(e) => last_err = Some(e),
            }
        }
        if self.rustxng_enabled || self.external_url.is_some() {
            self.ensure_daemon().await?;
            let _p = self.inflight.acquire().await.map_err(|_| anyhow!("limiter closed"))?;
            self.acquire_rate_slot().await;
            let max_s = limit.min(8).to_string();
            let req_url = reqwest::Url::parse_with_params(&format!("{}/search", self.base_url()), &[("q", q), ("format", "json"), ("categories", rustxng_cat), ("max_results", max_s.as_str())])?;
            let resp = crate::http_retry::send_with_retries(
                || self.http.get(req_url.clone()).timeout(Duration::from_secs(15)), "RustXNG", &[1, 2],
            ).await.with_context(|| format!("RustXNG request to {req_url}"))?;
            if !resp.status().is_success() { return Err(anyhow!("RustXNG HTTP {}", resp.status())); }
            let raw: serde_json::Value = crate::http_retry::read_bounded_json(resp, crate::http_retry::MAX_API_JSON_BYTES, "RustXNG").await?;
            let hits = parse_and_dedupe_hits(&raw, 8);
            let taken: Vec<_> = hits.iter().take(limit.min(8)).cloned().collect();
            if !fresh { self.cache.lock().put(key, (hits, None)); }
            return Ok(SearchResponse { query: q.into(), category: rustxng_cat.into(), hits: taken, knowledge_graph: None, cached: false });
        }
        if let Some(exa_key) = &self.exa_api_key {
            let _p = self.inflight.acquire().await.map_err(|_| anyhow!("limiter closed"))?;
            self.acquire_rate_slot().await;
            let hits = search_exa(&self.http, &self.exa_url, exa_key, q, limit, fresh, exa_cat).await?;
            return Ok(self.finish_search(fresh, key, q, label, hits, None));
        }
        Err(last_err.unwrap_or_else(|| anyhow!("No web search engine enabled. Run `mochi setup` -> Search to enable TinyFish (free), Firecrawl, Exa, FreeLLMApi, or local RustXNG.")))
    }
}

async fn search_freellmapi(http: &reqwest::Client, endpoint: &str, api_key: &str, query: &str, max_results: usize) -> Result<Vec<SearchHit>> {
    let payload = serde_json::json!({ "query": query, "max_results": max_results });
    let resp = crate::http_retry::send_with_retries(
        || http.post(endpoint).header("Authorization", format!("Bearer {api_key}")).timeout(Duration::from_secs(20)).json(&payload),
        "FreeLLMApi search", &[1, 2],
    ).await.with_context(|| format!("FreeLLMApi search request to {endpoint}"))?;
    if !resp.status().is_success() {
        let (status, body) = (resp.status(), crate::http_retry::read_bounded_error_text(resp).await);
        return Err(anyhow!("FreeLLMApi search HTTP {status}: {}", body.chars().take(200).collect::<String>()));
    }
    let raw: serde_json::Value = crate::http_retry::read_bounded_json(resp, crate::http_retry::MAX_API_JSON_BYTES, "FreeLLMApi search").await?;
    let def_eng = raw.get("engine").or_else(|| raw.get("provider")).and_then(|v| v.as_str()).unwrap_or("freellmapi");
    let mut hits = parse_and_dedupe_hits(&raw, max_results);
    for h in &mut hits { if h.engine == "web" { h.engine = format!("freellmapi:{def_eng}"); } }
    Ok(hits)
}

pub fn normalize_category(category: Option<&str>) -> Result<&'static str> {
    let raw = category.unwrap_or("general").trim().to_ascii_lowercase();
    if raw.is_empty() { return Ok("general"); }
    VALID_CATEGORIES.iter().copied().find(|&c| c == raw).ok_or_else(|| anyhow!("unknown category '{raw}' (valid: {})", VALID_CATEGORIES.join(", ")))
}

fn parse_and_dedupe_hits(raw: &serde_json::Value, max: usize) -> Vec<SearchHit> {
    let (mut seen, mut out) = (HashSet::new(), Vec::with_capacity(max));
    let Some(arr) = raw.get("results").and_then(|v| v.as_array()) else { return out };
    for item in arr {
        let Some(raw_url) = item.get("url").and_then(|v| v.as_str()) else { continue };
        let url = strip_tracking_params(raw_url);
        if !seen.insert(url.trim_end_matches('/').to_ascii_lowercase()) { continue; }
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
    let Ok(mut u) = reqwest::Url::parse(raw) else { return raw.to_string() };
    let kept: Vec<(String, String)> = u.query_pairs()
        .filter(|(k, _)| { let kl = k.to_ascii_lowercase(); !kl.starts_with("utm_") && !matches!(kl.as_str(), "fbclid" | "gclid" | "ref" | "mc_cid" | "mc_eid") })
        .map(|(k, v)| (k.into_owned(), v.into_owned())).collect();
    if kept.is_empty() { u.set_query(None); } else { u.query_pairs_mut().clear().extend_pairs(kept); }
    u.to_string()
}
