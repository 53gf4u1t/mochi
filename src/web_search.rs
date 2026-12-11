use crate::setup::resources_dir;
use anyhow::{Context, Result, anyhow};
use serde::{Deserialize, Serialize};
use std::collections::{HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::net::TcpStream;
use tokio::process::{Child, Command};
use tokio::sync::Semaphore;

pub const VALID_CATEGORIES: [&str; 10] = [
    "general", "it", "science", "news", "images", "videos", "music", "files", "social media", "maps",
];
const MAX_CACHE_ENTRIES: usize = 128;
const CACHE_TTL: Duration = Duration::from_secs(15 * 60);
const IDLE_SHUTDOWN: Duration = Duration::from_secs(10 * 60);

pub fn rustxng_bin_path(data_dir: &Path) -> PathBuf { resources_dir(data_dir).join("bin").join(if cfg!(windows) { "rustxng.exe" } else { "rustxng" }) }
pub fn rustxng_config_path(data_dir: &Path) -> PathBuf { resources_dir(data_dir).join("rustxng").join("settings.toml") }

pub fn ensure_rustxng_config(data_dir: &Path, port: u16) -> Result<PathBuf> {
    let path = rustxng_config_path(data_dir); if let Some(p) = path.parent() { fs::create_dir_all(p)?; }
    fs::write(&path, format!("# Mochi managed RustXNG overlay (all 10 built-in categories, 3s per-engine timeout)\n[server]\nbind_address = \"127.0.0.1\"\nport = {port}\n\n[search]\nformats = [\"json\"]\n\n[outgoing]\nrequest_timeout = 3.0\nmax_request_timeout = 4.5\npool_connections = 32\npool_maxsize = 8\n"))?;
    Ok(path)
}

pub const RUSTXNG_REPO_URL: &str = "https://github.com/kuboes/RustXNG.git";

pub fn install_rustxng(data_dir: &Path, port: u16, on_step: &mut dyn FnMut(&str)) -> Result<PathBuf> {
    let cfg_path = ensure_rustxng_config(data_dir, port)?;
    if let Some(bin) = find_rustxng_binary(data_dir) { verify_rustxng_config(&bin, &cfg_path)?; return Ok(bin); }
    on_step("Installing RustXNG metasearch engine into resources/bin/rustxng via cargo...");
    let root = resources_dir(data_dir); fs::create_dir_all(&root)?;
    let status = std::process::Command::new("cargo").args(["install", "--git", RUSTXNG_REPO_URL, "--locked", "--root"]).arg(&root).arg("rustxng").status().context("run `cargo install` for RustXNG")?;
    if !status.success() { return Err(anyhow!("`cargo install` for RustXNG exited non-zero")); }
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
    let name = if cfg!(windows) { "rustxng.exe" } else { "rustxng" };
    std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths).map(|d| d.join(name)).find(|p| p.is_file())
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchHit {
    pub title: String, pub url: String, pub snippet: String, pub engine: String,
}

#[derive(Debug, Clone)]
pub struct SearchResponse {
    pub query: String, pub category: String, pub hits: Vec<SearchHit>, pub cached: bool,
}

impl SearchResponse {
    pub fn format_compact(&self) -> String {
        if self.hits.is_empty() { return format!("No results for \"{}\" (category={}).", self.query, self.category); }
        let tag = if self.cached { " [cached]" } else { "" };
        let mut out = format!("Search \"{}\" ({}){tag} — {} results:\n", self.query, self.category, self.hits.len());
        for (i, h) in self.hits.iter().enumerate() {
            out.push_str(&format!("{}. {} [{}]\n   {}\n   {}\n", i + 1, h.title, h.engine, h.url, h.snippet));
        }
        out
    }
}

pub struct BoundedLru<K, V> { cap: usize, ttl: Duration, items: VecDeque<(K, V, Instant)> }
impl<K: PartialEq, V: Clone> BoundedLru<K, V> {
    pub fn new(cap: usize, ttl: Duration) -> Self { Self { cap: cap.max(1), ttl, items: VecDeque::with_capacity(cap.min(256)) } }
    pub fn get(&mut self, key: &K) -> Option<V> {
        let now = Instant::now();
        self.items.retain(|(_, _, ts)| now.duration_since(*ts) < self.ttl);
        let pos = self.items.iter().position(|(k, _, _)| k == key)?;
        let entry = self.items.remove(pos)?;
        let val = entry.1.clone();
        self.items.push_back(entry);
        Some(val)
    }
    pub fn put(&mut self, key: K, val: V) {
        self.items.retain(|(k, _, _)| k != &key);
        if self.items.len() >= self.cap { self.items.pop_front(); }
        self.items.push_back((key, val, Instant::now()));
    }
    pub fn len(&self) -> usize { self.items.len() }
    pub fn is_empty(&self) -> bool { self.items.is_empty() }
}

struct DaemonState { child: Option<Child>, last_used: Instant }

/// Managed RustXNG metasearch client with lazy spawn, 10m idle sleep, token-bucket limiter & bounded LRU cache.
pub struct RustXngClient {
    data_dir: PathBuf, port: u16, external_url: Option<String>, http: reqwest::Client,
    daemon: tokio::sync::Mutex<DaemonState>, cache: Mutex<BoundedLru<(String, String), Vec<SearchHit>>>,
    inflight: Arc<Semaphore>, next_slot: tokio::sync::Mutex<Instant>,
    cache_hits: std::sync::atomic::AtomicUsize, total_queries: std::sync::atomic::AtomicUsize,
}

impl RustXngClient {
    pub fn new(data_dir: PathBuf, port: u16, external_url: Option<String>) -> Self {
        let http = reqwest::Client::builder().timeout(Duration::from_secs(5)).user_agent("mochi-harness/0.1").build().unwrap_or_default();
        Self {
            data_dir, port, external_url: external_url.filter(|u| !u.trim().is_empty()), http,
            daemon: tokio::sync::Mutex::new(DaemonState { child: None, last_used: Instant::now() }),
            cache: Mutex::new(BoundedLru::new(MAX_CACHE_ENTRIES, CACHE_TTL)),
            inflight: Arc::new(Semaphore::new(2)), next_slot: tokio::sync::Mutex::new(Instant::now()),
            cache_hits: Default::default(), total_queries: Default::default(),
        }
    }

    pub fn base_url(&self) -> String {
        self.external_url.clone().unwrap_or_else(|| format!("http://127.0.0.1:{}", self.port)).trim_end_matches('/').to_string()
    }

    pub fn stats(&self) -> (usize, usize, usize) {
        let len = self.cache.lock().map(|c| c.len()).unwrap_or(0);
        (self.total_queries.load(std::sync::atomic::Ordering::Relaxed), self.cache_hits.load(std::sync::atomic::Ordering::Relaxed), len)
    }

    pub async fn shutdown_if_idle(&self) {
        let mut st = self.daemon.lock().await;
        if st.child.is_some() && st.last_used.elapsed() >= IDLE_SHUTDOWN && let Some(mut c) = st.child.take() {
            let _ = c.kill().await;
        }
    }

    async fn ensure_daemon(&self) -> Result<()> {
        if self.external_url.is_some() { return Ok(()); }
        let mut st = self.daemon.lock().await;
        st.last_used = Instant::now();
        if let Some(child) = &mut st.child && child.try_wait()?.is_none() { return Ok(()); }
        let bin = find_rustxng_binary(&self.data_dir)
            .ok_or_else(|| anyhow!("RustXNG binary not installed. Run `mochi setup` or configure `web_search_url`."))?;
        let cfg_path = ensure_rustxng_config(&self.data_dir, self.port)?;
        let mut cmd = Command::new(&bin);
        cmd.args(["--bind", "127.0.0.1", "--port", &self.port.to_string(), "--config"])
            .arg(&cfg_path).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).kill_on_drop(true);
        st.child = Some(cmd.spawn().with_context(|| format!("spawn {}", bin.display()))?);
        let addr = format!("127.0.0.1:{}", self.port);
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
        let q = query.trim();
        if q.is_empty() { return Err(anyhow!("search query cannot be empty")); }
        let cat = normalize_category(category)?;
        self.total_queries.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let key = (q.to_ascii_lowercase(), cat.to_string());
        if let Some(hits) = self.cache.lock().unwrap().get(&key) {
            self.cache_hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Ok(SearchResponse { query: q.into(), category: cat.into(), hits: hits.into_iter().take(limit.clamp(1, 8)).collect(), cached: true });
        }
        self.ensure_daemon().await?;
        let _permit = self.inflight.acquire().await.map_err(|_| anyhow!("limiter closed"))?;
        self.acquire_rate_slot().await;
        let max_s = limit.clamp(1, 8).to_string();
        let req_url = reqwest::Url::parse_with_params(&format!("{}/search", self.base_url()), &[("q", q), ("format", "json"), ("categories", cat), ("max_results", max_s.as_str())])?;
        let resp = self.http.get(req_url.clone()).send().await.with_context(|| format!("RustXNG request to {req_url}"))?;
        if !resp.status().is_success() { return Err(anyhow!("RustXNG HTTP {}", resp.status())); }
        let raw: serde_json::Value = resp.json().await.context("parse RustXNG JSON")?;
        let hits = parse_and_dedupe_hits(&raw, 8);
        self.cache.lock().unwrap().put(key, hits.clone());
        Ok(SearchResponse { query: q.into(), category: cat.into(), hits: hits.into_iter().take(limit.clamp(1, 8)).collect(), cached: false })
    }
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
