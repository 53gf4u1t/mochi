use crate::web_search::BoundedLru;
use anyhow::{Context, Result, anyhow};
use dom_smoothie::{Config as ReadabilityCfg, Readability, TextMode};
use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::Semaphore;

const MAX_FETCH_CACHE: usize = 64;
const FETCH_CACHE_TTL: Duration = Duration::from_secs(15 * 60);
const MAX_RAW_BYTES: usize = 1_500_000;
pub const DEFAULT_MAX_CHARS: usize = 10_000;

#[derive(Debug, Clone)]
pub struct FetchedPage {
    pub url: String, pub title: String, pub markdown: String, pub truncated: bool, pub cached: bool,
}

impl FetchedPage {
    pub fn format_compact(&self) -> String {
        let tag = if self.cached { " [cached]" } else { "" };
        let trunc = if self.truncated { "\n[truncated to protect context window]" } else { "" };
        if self.title.is_empty() { format!("URL: {}{tag}\n{}\n{trunc}", self.url, self.markdown) }
        else { format!("# {}{tag}\nURL: {}\n\n{}{trunc}", self.title, self.url, self.markdown) }
    }
}

/// Fast, low-RAM local web fetcher: SSRF guard + streaming 1.5MB cap + scoped Readability/Markdown + bounded LRU cache.
pub struct WebFetcher {
    http: reqwest::Client,
    cache: Mutex<BoundedLru<String, (String, String, bool)>>,
    host_slots: tokio::sync::Mutex<HashMap<String, Instant>>,
    inflight: Arc<Semaphore>,
    max_chars: usize,
    allow_loopback: bool,
}

impl Default for WebFetcher {
    fn default() -> Self { Self::new(DEFAULT_MAX_CHARS, false) }
}

impl WebFetcher {
    pub fn new(max_chars: usize, allow_loopback: bool) -> Self {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(10))
            .redirect(reqwest::redirect::Policy::limited(5))
            .user_agent("Mozilla/5.0 (compatible; MochiHarness/0.1; +https://github.com/53gf4u1t/mochi)")
            .build().unwrap_or_default();
        Self {
            http, cache: Mutex::new(BoundedLru::new(MAX_FETCH_CACHE, FETCH_CACHE_TTL)),
            host_slots: tokio::sync::Mutex::new(HashMap::new()),
            inflight: Arc::new(Semaphore::new(4)), max_chars: max_chars.clamp(2_000, 12_000), allow_loopback,
        }
    }

    async fn acquire_host_slot(&self, host: &str) {
        let wait = {
            let mut map = self.host_slots.lock().await;
            let now = Instant::now();
            if map.len() > 128 { map.retain(|_, ts| *ts > now); }
            let next = map.entry(host.to_ascii_lowercase()).or_insert(now);
            let target = (*next).max(now);
            *next = target + Duration::from_secs(1);
            target.saturating_duration_since(now)
        };
        if !wait.is_zero() { tokio::time::sleep(wait).await; }
    }

    pub async fn fetch(&self, raw_url: &str) -> Result<FetchedPage> {
        let parsed = validate_safe_url(raw_url, self.allow_loopback).await?;
        let canonical = parsed.to_string();
        if let Some((title, markdown, truncated)) = self.cache.lock().unwrap().get(&canonical) {
            return Ok(FetchedPage { url: canonical, title, markdown, truncated, cached: true });
        }
        let host = parsed.host_str().unwrap_or("").to_string();
        let _permit = self.inflight.acquire().await.map_err(|_| anyhow!("fetch semaphore closed"))?;
        self.acquire_host_slot(&host).await;

        let mut resp = self.http.get(parsed.clone()).send().await.with_context(|| format!("GET {canonical}"))?;
        if !resp.status().is_success() { return Err(anyhow!("HTTP {} fetching {canonical}", resp.status())); }
        let ct = resp.headers().get(reqwest::header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).unwrap_or("").to_ascii_lowercase();
        let mut raw = Vec::with_capacity(64 * 1024);
        while let Some(chunk) = resp.chunk().await.context("read response chunk")? {
            let take = chunk.len().min(MAX_RAW_BYTES.saturating_sub(raw.len()));
            raw.extend_from_slice(&chunk[..take]);
            if raw.len() >= MAX_RAW_BYTES { break; }
        }
        let body = String::from_utf8_lossy(&raw).into_owned();
        drop(raw);

        // Extract cleanly inside a tight lexical scope so any HTML DOM is freed immediately!
        let (title, cleaned) = if ct.contains("html") || body.trim_start().starts_with('<') {
            extract_readable_markdown(&body, &canonical)
        } else {
            (String::new(), body)
        };
        let (markdown, truncated) = cap_chars(&cleaned, self.max_chars);
        self.cache.lock().unwrap().put(canonical.clone(), (title.clone(), markdown.clone(), truncated));
        Ok(FetchedPage { url: canonical, title, markdown, truncated, cached: false })
    }
}

pub fn extract_readable_markdown(html: &str, url: &str) -> (String, String) {
    let cfg = ReadabilityCfg { text_mode: TextMode::Markdown, ..Default::default() };
    if let Ok(mut rd) = Readability::new(html, Some(url), Some(cfg)) && let Ok(art) = rd.parse() {
        let md = if art.text_content.trim().len() >= 120 {
            art.text_content.to_string()
        } else {
            html2text::from_read(art.content.as_ref().as_bytes(), 100).unwrap_or_else(|_| art.text_content.to_string())
        };
        let compact = collapse_blank_lines(&md);
        if !compact.is_empty() { return (art.title.trim().to_string(), compact); }
    }
    let fallback = html2text::from_read(html.as_bytes(), 100).unwrap_or_default();
    (String::new(), collapse_blank_lines(&fallback))
}

fn collapse_blank_lines(text: &str) -> String {
    let mut out = String::with_capacity(text.len().min(16_384));
    let mut blanks = 0usize;
    for line in text.lines() {
        let t = line.trim_end();
        if t.is_empty() {
            blanks += 1;
            if blanks <= 1 && !out.is_empty() { out.push('\n'); }
        } else {
            blanks = 0;
            out.push_str(t);
            out.push('\n');
        }
    }
    out.trim().to_string()
}

fn cap_chars(s: &str, max_chars: usize) -> (String, bool) {
    if s.chars().count() <= max_chars { return (s.to_string(), false); }
    (s.chars().take(max_chars).collect(), true)
}

pub async fn validate_safe_url(raw: &str, allow_loopback: bool) -> Result<reqwest::Url> {
    let u = reqwest::Url::parse(raw.trim()).with_context(|| format!("invalid URL '{raw}'"))?;
    if !matches!(u.scheme(), "http" | "https") { return Err(anyhow!("blocked non-HTTP(S) URL scheme '{}'", u.scheme())); }
    let host = u.host_str().ok_or_else(|| anyhow!("URL missing host"))?;
    let hl = host.to_ascii_lowercase();
    if !allow_loopback && (hl == "localhost" || hl.ends_with(".local") || hl.ends_with(".internal")) {
        return Err(anyhow!("SSRF guard blocked local host '{host}'"));
    }
    if let Ok(ip) = host.trim_matches(|c| c == '[' || c == ']').parse::<IpAddr>() {
        if !allow_loopback && is_private_ip(ip) { return Err(anyhow!("SSRF guard blocked private IP '{ip}'")); }
        return Ok(u);
    }
    let port = u.port_or_known_default().unwrap_or(80);
    if let Ok(addrs) = tokio::net::lookup_host((host, port)).await {
        for addr in addrs {
            if !allow_loopback && is_private_ip(addr.ip()) {
                return Err(anyhow!("SSRF guard blocked private resolved IP '{}' for '{host}'", addr.ip()));
            }
        }
    }
    Ok(u)
}

fn is_private_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_private_v4(v4),
        IpAddr::V6(v6) => v6.is_loopback() || v6.is_unspecified() || is_private_v6(v6),
    }
}
fn is_private_v4(ip: Ipv4Addr) -> bool {
    ip.is_private() || ip.is_loopback() || ip.is_link_local() || ip.is_unspecified() || ip.is_broadcast() || ip.is_multicast()
        || (ip.octets()[0] == 100 && (ip.octets()[1] & 0b1100_0000) == 64)
}
fn is_private_v6(ip: Ipv6Addr) -> bool {
    let s = ip.segments()[0];
    (s & 0xfe00) == 0xfc00 || (s & 0xffc0) == 0xfe80
}
