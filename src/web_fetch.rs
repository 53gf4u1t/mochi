use crate::{
    config::UserSettings,
    tinyfish::{TINYFISH_FETCH_URL, TinyFetchFormat, TinyFetchItem, fetch_tinyfish_batch, should_escalate_to_tinyfish},
    web_search::BoundedLru,
};
use anyhow::{Context, Result, anyhow};
use dom_smoothie::{Config as ReadabilityCfg, Readability, TextMode};
use futures::stream::{self, StreamExt};
use ipnet::{Ipv4Net, Ipv6Net};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};
use tokio::sync::Semaphore;

const MAX_FETCH_CACHE: usize = 64;
const FETCH_CACHE_TTL: Duration = Duration::from_secs(15 * 60);
const MAX_RAW_BYTES: usize = 1_500_000;
const MAX_REDIRECTS: usize = 5;
pub const DEFAULT_MAX_CHARS: usize = 10_000;

#[derive(Debug, Clone, Copy, Default)]
pub struct FetchOptions {
    pub format: TinyFetchFormat,
    pub render: bool,
}

#[derive(Debug, Clone)]
pub struct FetchedPage {
    pub url: String,
    pub title: String,
    pub markdown: String,
    pub author: Option<String>,
    pub published_date: Option<String>,
    pub rendered: bool,
    pub truncated: bool,
    pub cached: bool,
}

impl FetchedPage {
    pub fn format_compact(&self) -> String {
        let mut tags = Vec::new();
        if self.rendered { tags.push("tinyfish"); }
        if self.cached { tags.push("cached"); }
        let tag = if tags.is_empty() { String::new() } else { format!(" [{}]", tags.join(", ")) };
        let trunc = if self.truncated { "\n[truncated to protect context window]" } else { "" };
        let mut meta = Vec::new();
        if let Some(a) = &self.author { meta.push(format!("Author: {a}")); }
        if let Some(d) = &self.published_date { meta.push(format!("Published: {d}")); }
        let meta_line = if meta.is_empty() { String::new() } else { format!("{}\n", meta.join(" · ")) };
        if self.title.is_empty() {
            format!("URL: {}{tag}\n{meta_line}{}\n{trunc}", self.url, self.markdown)
        } else {
            format!("# {}{tag}\nURL: {}\n{meta_line}\n{}{trunc}", self.title, self.url, self.markdown)
        }
    }
}

type CachedFetch = (String, String, String, Option<String>, Option<String>, bool, bool);

/// DNS resolver that validates every resolved IP at connect time (prevents DNS-rebinding TOCTOU SSRF).
struct SafeDnsResolver {
    allow_loopback: bool,
}

impl reqwest::dns::Resolve for SafeDnsResolver {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        let host = name.as_str().to_string();
        let allow_loopback = self.allow_loopback;
        Box::pin(async move {
            let addrs: Vec<SocketAddr> = tokio::net::lookup_host((host.as_str(), 0)).await?.collect();
            if addrs.is_empty() {
                return Err(Box::new(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!("DNS resolution returned no addresses for '{host}'"),
                )) as Box<dyn std::error::Error + Send + Sync>);
            }
            for addr in &addrs {
                if !allow_loopback && is_private_ip(addr.ip()) {
                    return Err(Box::new(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        format!("SSRF guard blocked private resolved IP '{}' for '{host}'", addr.ip()),
                    )) as Box<dyn std::error::Error + Send + Sync>);
                }
            }
            Ok(Box::new(addrs.into_iter()) as reqwest::dns::Addrs)
        })
    }
}

/// Fast, SSRF-hardened local web fetcher + TinyFish cloud-browser batch/multi-format escalation.
pub struct WebFetcher {
    http: reqwest::Client,
    cache: Mutex<BoundedLru<String, CachedFetch>>,
    host_slots: tokio::sync::Mutex<HashMap<String, Instant>>,
    inflight: Arc<Semaphore>,
    max_chars: usize,
    allow_loopback: bool,
    tinyfish_api_key: Option<String>,
    tinyfish_url: String,
}

impl Default for WebFetcher {
    fn default() -> Self {
        let tf_key = UserSettings::load_from(UserSettings::config_file_path())
            .ok().filter(|s| s.is_tinyfish_active()).and_then(|s| s.resolve_tinyfish_api_key());
        Self::new(DEFAULT_MAX_CHARS, false).with_tinyfish(tf_key, None)
    }
}

enum LocalFetchOutcome {
    Done(FetchedPage),
    EscalateToTinyfish { idx: usize, canonical: String, cache_key: String, fallback: Result<FetchedPage> },
    Err(anyhow::Error),
}

impl WebFetcher {
    pub fn new(max_chars: usize, allow_loopback: bool) -> Self {
        // Redirects disabled here — every hop is manually validated via `validate_safe_url` in `get_with_safe_redirects`.
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(8))
            .timeout(Duration::from_secs(15))
            .redirect(reqwest::redirect::Policy::none())
            .dns_resolver(Arc::new(SafeDnsResolver { allow_loopback }))
            .user_agent("Mozilla/5.0 (compatible; MochiHarness/0.1; +https://github.com/53gf4u1t/mochi)")
            .build()
            .unwrap_or_default();
        Self {
            http,
            cache: Mutex::new(BoundedLru::new(MAX_FETCH_CACHE, FETCH_CACHE_TTL)),
            host_slots: tokio::sync::Mutex::new(HashMap::new()),
            inflight: Arc::new(Semaphore::new(4)),
            max_chars: max_chars.clamp(2_000, 12_000),
            allow_loopback,
            tinyfish_api_key: None,
            tinyfish_url: TINYFISH_FETCH_URL.into(),
        }
    }

    pub fn with_tinyfish(mut self, api_key: Option<String>, endpoint: Option<String>) -> Self {
        self.tinyfish_api_key = api_key.filter(|s| !s.trim().is_empty());
        if let Some(ep) = endpoint { self.tinyfish_url = ep; }
        self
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

    /// Follows up to `MAX_REDIRECTS` HTTP 3xx hops, running `validate_safe_url` on EVERY target URL.
    async fn get_with_safe_redirects(&self, initial: reqwest::Url) -> Result<(reqwest::Url, reqwest::Response)> {
        let mut cur = initial;
        for _ in 0..=MAX_REDIRECTS {
            let host = cur.host_str().unwrap_or("").to_string();
            self.acquire_host_slot(&host).await;
            let resp = self.http.get(cur.clone()).send().await.with_context(|| format!("GET {cur}"))?;
            if resp.status().is_redirection()
                && let Some(loc) = resp.headers().get(reqwest::header::LOCATION).and_then(|v| v.to_str().ok())
            {
                let next_url = cur.join(loc).with_context(|| format!("invalid redirect '{loc}' from {cur}"))?;
                cur = validate_safe_url(next_url.as_str(), self.allow_loopback).await?;
                continue;
            }
            return Ok((cur, resp));
        }
        Err(anyhow!("too many redirects (>{MAX_REDIRECTS}) fetching {cur}"))
    }

    async fn fetch_local_once(&self, idx: usize, parsed: reqwest::Url, cache_key: String, opts: FetchOptions) -> LocalFetchOutcome {
        let canonical = parsed.to_string();
        let _permit = match self.inflight.acquire().await {
            Ok(p) => p,
            Err(_) => return LocalFetchOutcome::Err(anyhow!("fetch semaphore closed")),
        };
        let (final_url, mut resp) = match self.get_with_safe_redirects(parsed).await {
            Ok(pair) => pair,
            Err(e) => return LocalFetchOutcome::Err(e),
        };
        let final_str = final_url.to_string();
        if !resp.status().is_success() {
            let code = resp.status().as_u16();
            let err = anyhow!("HTTP {} fetching {final_str}", resp.status());
            if should_escalate_to_tinyfish(Some(code), "", "") && self.tinyfish_api_key.is_some() {
                return LocalFetchOutcome::EscalateToTinyfish { idx, canonical, cache_key, fallback: Err(err) };
            }
            return LocalFetchOutcome::Err(err);
        }
        let ct = resp.headers().get(reqwest::header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).unwrap_or("").to_ascii_lowercase();
        let mut raw = Vec::with_capacity(64 * 1024);
        loop {
            match resp.chunk().await {
                Ok(Some(chunk)) => {
                    let take = chunk.len().min(MAX_RAW_BYTES.saturating_sub(raw.len()));
                    raw.extend_from_slice(&chunk[..take]);
                    if raw.len() >= MAX_RAW_BYTES { break; }
                }
                Ok(None) => break,
                Err(e) => return LocalFetchOutcome::Err(anyhow!("read response chunk: {e}")),
            }
        }
        let body = String::from_utf8_lossy(&raw).into_owned();
        drop(raw);

        let is_html = ct.contains("html") || body.trim_start().starts_with('<');
        let (title, cleaned) = if is_html && opts.format == TinyFetchFormat::Markdown {
            extract_readable_markdown(&body, &final_str)
        } else {
            (String::new(), body.clone())
        };
        let needs_escalation = is_html && should_escalate_to_tinyfish(None, &body, &cleaned) && self.tinyfish_api_key.is_some();
        let (markdown, truncated) = cap_chars(&cleaned, self.max_chars);
        let page = FetchedPage {
            url: final_str.clone(), title: title.clone(), markdown: markdown.clone(),
            author: None, published_date: None, rendered: false, truncated, cached: false,
        };
        if needs_escalation {
            return LocalFetchOutcome::EscalateToTinyfish { idx, canonical, cache_key, fallback: Ok(page) };
        }
        self.cache.lock().put(cache_key, (final_str, title, markdown, None, None, false, truncated));
        LocalFetchOutcome::Done(page)
    }

    pub async fn fetch(&self, raw_url: &str) -> Result<FetchedPage> {
        self.fetch_with_options(raw_url, FetchOptions::default()).await
    }

    pub async fn fetch_with_options(&self, raw_url: &str, opts: FetchOptions) -> Result<FetchedPage> {
        let parsed = validate_safe_url(raw_url, self.allow_loopback).await?;
        let canonical = parsed.to_string();
        let cache_key = format!("{}:{}:{}", opts.format.as_str(), opts.render, canonical);
        if let Some((final_url, title, markdown, author, published_date, rendered, truncated)) = self.cache.lock().get(&cache_key) {
            return Ok(FetchedPage { url: final_url, title, markdown, author, published_date, rendered, truncated, cached: true });
        }
        if (opts.render || opts.format != TinyFetchFormat::Markdown) && let Some(tf_key) = &self.tinyfish_api_key {
            let batch = fetch_tinyfish_batch(crate::fs_util::shared_http(), &self.tinyfish_url, tf_key, std::slice::from_ref(&canonical), opts.format).await?;
            if let Some(item) = batch.results.into_iter().next() {
                return Ok(self.cache_and_build_tinyfish(&cache_key, item));
            }
            if let Some((_, err)) = batch.errors.into_iter().next() {
                return Err(anyhow!("TinyFish fetch failed for {canonical}: {err}"));
            }
        }
        match self.fetch_local_once(0, parsed, cache_key, opts).await {
            LocalFetchOutcome::Done(page) => Ok(page),
            LocalFetchOutcome::Err(e) => Err(e),
            LocalFetchOutcome::EscalateToTinyfish { canonical, cache_key, fallback, .. } => {
                if let Some(tf_key) = &self.tinyfish_api_key
                    && let Ok(batch) = fetch_tinyfish_batch(crate::fs_util::shared_http(), &self.tinyfish_url, tf_key, std::slice::from_ref(&canonical), opts.format).await
                    && let Some(item) = batch.results.into_iter().next()
                {
                    return Ok(self.cache_and_build_tinyfish(&cache_key, item));
                }
                if let Ok(ref page) = fallback {
                    self.cache.lock().put(cache_key, (page.url.clone(), page.title.clone(), page.markdown.clone(), None, None, false, page.truncated));
                }
                fallback
            }
        }
    }

    /// True parallel multi-URL batch fetch (up to 4 concurrent local fetches + single batched TinyFish POST).
    pub async fn fetch_batch(&self, raw_urls: &[String], opts: FetchOptions) -> Vec<Result<FetchedPage>> {
        if raw_urls.len() <= 1 {
            return match raw_urls.first() {
                Some(u) => vec![self.fetch_with_options(u, opts).await],
                None => Vec::new(),
            };
        }
        let mut out: Vec<Option<Result<FetchedPage>>> = (0..raw_urls.len()).map(|_| None).collect();
        let mut validated: Vec<(usize, reqwest::Url, String, String)> = Vec::new();
        for (i, raw) in raw_urls.iter().enumerate() {
            match validate_safe_url(raw, self.allow_loopback).await {
                Ok(parsed) => {
                    let canonical = parsed.to_string();
                    let ck = format!("{}:{}:{}", opts.format.as_str(), opts.render, canonical);
                    if let Some((fu, title, md, author, pub_d, rend, trunc)) = self.cache.lock().get(&ck) {
                        out[i] = Some(Ok(FetchedPage { url: fu, title, markdown: md, author, published_date: pub_d, rendered: rend, truncated: trunc, cached: true }));
                    } else {
                        validated.push((i, parsed, canonical, ck));
                    }
                }
                Err(e) => out[i] = Some(Err(e)),
            }
        }
        if !validated.is_empty() && (opts.render || opts.format != TinyFetchFormat::Markdown)
            && let Some(tf_key) = &self.tinyfish_api_key
        {
            let batch_urls: Vec<String> = validated.iter().map(|(_, _, u, _)| u.clone()).collect();
            match fetch_tinyfish_batch(crate::fs_util::shared_http(), &self.tinyfish_url, tf_key, &batch_urls, opts.format).await {
                Ok(batch) => {
                    let mut by_url: HashMap<String, TinyFetchItem> = batch.results.into_iter().map(|it| (it.url.clone(), it)).collect();
                    let err_by_url: HashMap<String, String> = batch.errors.into_iter().collect();
                    for (idx, _, canonical, ck) in validated {
                        if let Some(item) = by_url.remove(&canonical) {
                            out[idx] = Some(Ok(self.cache_and_build_tinyfish(&ck, item)));
                        } else {
                            let msg = err_by_url.get(&canonical).cloned().unwrap_or_else(|| "missing from TinyFish batch".into());
                            out[idx] = Some(Err(anyhow!("TinyFish fetch failed for {canonical}: {msg}")));
                        }
                    }
                }
                Err(e) => for (idx, _, _, _) in validated { out[idx] = Some(Err(anyhow!("{e}"))); },
            }
            return out.into_iter().map(|r| r.unwrap_or_else(|| Err(anyhow!("unfilled fetch slot")))).collect();
        }
        // True concurrent local fetch, then batch all escalated URLs into ONE TinyFish POST!
        let local_results: Vec<(usize, LocalFetchOutcome)> = stream::iter(validated)
            .map(|(idx, parsed, _, ck)| async move { (idx, self.fetch_local_once(idx, parsed, ck, opts).await) })
            .buffer_unordered(4)
            .collect()
            .await;

        let mut escalated: Vec<(usize, String, String, Result<FetchedPage>)> = Vec::new();
        for (idx, outcome) in local_results {
            match outcome {
                LocalFetchOutcome::Done(page) => out[idx] = Some(Ok(page)),
                LocalFetchOutcome::Err(e) => out[idx] = Some(Err(e)),
                LocalFetchOutcome::EscalateToTinyfish { idx, canonical, cache_key, fallback } => {
                    escalated.push((idx, canonical, cache_key, fallback));
                }
            }
        }
        if !escalated.is_empty() && let Some(tf_key) = &self.tinyfish_api_key {
            let urls: Vec<String> = escalated.iter().map(|(_, u, _, _)| u.clone()).collect();
            let mut by_url: HashMap<String, TinyFetchItem> = fetch_tinyfish_batch(crate::fs_util::shared_http(), &self.tinyfish_url, tf_key, &urls, opts.format)
                .await
                .map(|b| b.results.into_iter().map(|it| (it.url.clone(), it)).collect())
                .unwrap_or_default();
            for (idx, canonical, ck, fallback) in escalated {
                if let Some(item) = by_url.remove(&canonical) {
                    out[idx] = Some(Ok(self.cache_and_build_tinyfish(&ck, item)));
                } else {
                    if let Ok(ref page) = fallback {
                        self.cache.lock().put(ck, (page.url.clone(), page.title.clone(), page.markdown.clone(), None, None, false, page.truncated));
                    }
                    out[idx] = Some(fallback);
                }
            }
        }
        out.into_iter().map(|r| r.unwrap_or_else(|| Err(anyhow!("unfilled fetch slot")))).collect()
    }

    fn cache_and_build_tinyfish(&self, cache_key: &str, item: TinyFetchItem) -> FetchedPage {
        let body = if item.format == TinyFetchFormat::Markdown { collapse_blank_lines(&item.content) } else { item.content };
        let (markdown, truncated) = cap_chars(&body, self.max_chars);
        self.cache.lock().put(
            cache_key.to_string(),
            (item.final_url.clone(), item.title.clone(), markdown.clone(), item.author.clone(), item.published_date.clone(), true, truncated),
        );
        FetchedPage {
            url: item.final_url, title: item.title, markdown, author: item.author,
            published_date: item.published_date, rendered: true, truncated, cached: false,
        }
    }
}

pub fn extract_readable_markdown(html: &str, url: &str) -> (String, String) {
    let cfg = ReadabilityCfg { text_mode: TextMode::Markdown, ..Default::default() };
    if let Ok(mut rd) = Readability::new(html, Some(url), Some(cfg)) && let Ok(art) = rd.parse() {
        let md = if art.text_content.trim().len() >= 120 { art.text_content.to_string() }
            else { let stripped = crate::fs_util::strip_html_fallback(art.content.as_ref()); if stripped.trim().is_empty() { art.text_content.to_string() } else { stripped } };
        let compact = collapse_blank_lines(&md);
        if !compact.is_empty() { return (art.title.trim().to_string(), compact); }
    }
    let fallback = crate::fs_util::strip_html_fallback(html);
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
    match s.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => (s[..byte_idx].to_string(), true),
        None => (s.to_string(), false),
    }
}

pub async fn validate_safe_url(raw: &str, allow_loopback: bool) -> Result<reqwest::Url> {
    let u = reqwest::Url::parse(raw.trim()).with_context(|| format!("invalid URL '{raw}'"))?;
    if !matches!(u.scheme(), "http" | "https") { return Err(anyhow!("blocked non-HTTP(S) URL scheme '{}'", u.scheme())); }
    let host = u.host_str().ok_or_else(|| anyhow!("URL missing host"))?;
    let hl = host.to_ascii_lowercase();
    if !allow_loopback && (hl == "localhost" || hl.ends_with(".localhost") || hl.ends_with(".local") || hl.ends_with(".internal")) {
        return Err(anyhow!("SSRF guard blocked local host '{host}'"));
    }
    if let Ok(ip) = host.trim_matches(|c| c == '[' || c == ']').parse::<IpAddr>() {
        if !allow_loopback && is_private_ip(ip) { return Err(anyhow!("SSRF guard blocked private IP '{ip}'")); }
        return Ok(u);
    }
    let port = u.port_or_known_default().unwrap_or(80);
    let addrs: Vec<SocketAddr> = tokio::net::lookup_host((host, port)).await
        .with_context(|| format!("SSRF guard: DNS resolution failed for '{host}'"))?
        .collect();
    if addrs.is_empty() {
        return Err(anyhow!("SSRF guard: DNS returned no addresses for '{host}'"));
    }
    for addr in addrs {
        if !allow_loopback && is_private_ip(addr.ip()) {
            return Err(anyhow!("SSRF guard blocked private resolved IP '{}' for '{host}'", addr.ip()));
        }
    }
    Ok(u)
}

fn non_global_v4_nets() -> &'static [Ipv4Net] {
    static NETS: OnceLock<Vec<Ipv4Net>> = OnceLock::new();
    NETS.get_or_init(|| {
        [
            "0.0.0.0/8",       // RFC 1122 "this network"
            "10.0.0.0/8",      // RFC 1918
            "100.64.0.0/10",   // RFC 6598 CGNAT
            "127.0.0.0/8",     // Loopback
            "169.254.0.0/16",  // Link-local / cloud metadata
            "172.16.0.0/12",   // RFC 1918
            "192.0.0.0/24",    // IETF Protocol Assignments
            "192.0.2.0/24",    // TEST-NET-1
            "192.168.0.0/16",  // RFC 1918
            "198.18.0.0/15",   // Benchmarking
            "198.51.100.0/24", // TEST-NET-2
            "203.0.113.0/24",  // TEST-NET-3
            "224.0.0.0/4",     // Multicast
            "240.0.0.0/4",     // Reserved / Broadcast
        ].iter().map(|s| s.parse().unwrap()).collect()
    })
}

fn non_global_v6_nets() -> &'static [Ipv6Net] {
    static NETS: OnceLock<Vec<Ipv6Net>> = OnceLock::new();
    NETS.get_or_init(|| {
        [
            "::/128",          // Unspecified
            "::1/128",         // Loopback
            "64:ff9b::/96",    // NAT64
            "100::/64",        // Discard-Only
            "fc00::/7",        // Unique local
            "fe80::/10",       // Link-local
            "ff00::/8",        // Multicast
        ].iter().map(|s| s.parse().unwrap()).collect()
    })
}

pub fn is_private_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_private_v4(v4),
        IpAddr::V6(v6) => {
            if let Some(mapped) = v6.to_ipv4_mapped() {
                return is_private_v4(mapped);
            }
            is_private_v6(v6)
        }
    }
}

fn is_private_v4(ip: Ipv4Addr) -> bool {
    non_global_v4_nets().iter().any(|n| n.contains(&ip))
}

fn is_private_v6(ip: Ipv6Addr) -> bool {
    non_global_v6_nets().iter().any(|n| n.contains(&ip))
}
