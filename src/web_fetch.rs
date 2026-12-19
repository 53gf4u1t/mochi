use crate::{
    config::UserSettings,
    firecrawl::{FIRECRAWL_SCRAPE_URL, scrape_firecrawl},
    tinyfish::{TINYFISH_FETCH_URL, TinyFetchFormat, TinyFetchItem, fetch_tinyfish_batch, should_escalate_to_tinyfish},
    web_search::BoundedLru,
};
use anyhow::{Context, Result, anyhow};
use dom_smoothie::{Config as ReadabilityCfg, Readability, TextMode};
use futures::stream::{self, StreamExt};
use ipnet::{Ipv4Net, Ipv6Net};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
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
    pub provider: Option<String>,
    pub truncated: bool,
    pub cached: bool,
}

impl FetchedPage {
    pub fn format_compact(&self) -> String {
        let mut tags = Vec::new();
        if let Some(p) = &self.provider { tags.push(p.as_str()); } else if self.rendered { tags.push("cloud"); }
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
    fn into_cached(mut self) -> Self { self.cached = true; self }
}

struct SafeDnsResolver { allow_loopback: bool }

impl reqwest::dns::Resolve for SafeDnsResolver {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        let (host, allow_loopback) = (name.as_str().to_string(), self.allow_loopback);
        Box::pin(async move {
            let addrs: Vec<SocketAddr> = tokio::net::lookup_host((host.as_str(), 0)).await?.collect();
            if addrs.is_empty() {
                return Err(Box::new(std::io::Error::new(std::io::ErrorKind::NotFound, format!("DNS resolution returned no addresses for '{host}'"))) as Box<dyn std::error::Error + Send + Sync>);
            }
            for addr in &addrs {
                if is_blocked_ip(addr.ip(), allow_loopback) {
                    return Err(Box::new(std::io::Error::new(std::io::ErrorKind::PermissionDenied, format!("SSRF guard blocked private resolved IP '{}' for '{host}'", addr.ip()))) as Box<dyn std::error::Error + Send + Sync>);
                }
            }
            Ok(Box::new(addrs.into_iter()) as reqwest::dns::Addrs)
        })
    }
}

pub struct WebFetcher {
    http: reqwest::Client,
    cache: Mutex<BoundedLru<String, FetchedPage>>,
    host_slots: tokio::sync::Mutex<HashMap<String, Instant>>,
    inflight: Arc<Semaphore>,
    max_chars: usize,
    allow_loopback: bool,
    tinyfish_api_key: Option<String>,
    tinyfish_url: String,
    firecrawl_enabled: bool,
    firecrawl_api_key: Option<String>,
    firecrawl_url: String,
}

impl Default for WebFetcher {
    fn default() -> Self {
        let s = UserSettings::load_from(UserSettings::config_file_path()).ok();
        let tf_key = s.as_ref().filter(|x| x.is_tinyfish_active()).and_then(|x| x.resolve_tinyfish_api_key());
        let fc_enabled = s.as_ref().is_some_and(UserSettings::is_firecrawl_active);
        let fc_key = s.as_ref().and_then(UserSettings::resolve_firecrawl_api_key);
        Self::new(DEFAULT_MAX_CHARS, false).with_tinyfish(tf_key, None).with_firecrawl(fc_enabled, fc_key, None)
    }
}

enum LocalFetchOutcome {
    Done(FetchedPage),
    Escalate { idx: usize, canonical: String, cache_key: String, fallback: Result<FetchedPage> },
    Err(anyhow::Error),
}

struct CloudFetchJob { idx: usize, canonical: String, cache_key: String, fallback: Option<Result<FetchedPage>>, last_err: Option<String> }

fn decode_text_or_binary(raw: &[u8], capped: bool) -> std::result::Result<String, Option<String>> {
    if let Some(kind) = infer::get(raw) && kind.matcher_type() != infer::MatcherType::Text {
        return Err(Some(kind.mime_type().to_string()));
    }
    match std::str::from_utf8(raw) {
        Ok(s) => Ok(s.to_string()),
        Err(e) if capped && e.error_len().is_none() => Ok(std::str::from_utf8(&raw[..e.valid_up_to()]).unwrap_or("").to_string()),
        Err(_) => Err(None),
    }
}

impl WebFetcher {
    pub fn new(max_chars: usize, allow_loopback: bool) -> Self {
        let resolver = Arc::new(SafeDnsResolver { allow_loopback });
        let http = crate::fs_util::build_http_client(|b| {
            b.connect_timeout(Duration::from_secs(8))
                .timeout(Duration::from_secs(15))
                .redirect(reqwest::redirect::Policy::none())
                .dns_resolver(Arc::clone(&resolver))
                .user_agent("Mozilla/5.0 (compatible; MochiHarness/0.1; +https://github.com/53gf4u1t/mochi)")
        }).expect("TLS HTTP client with SafeDnsResolver init");
        Self {
            http, cache: Mutex::new(BoundedLru::new(MAX_FETCH_CACHE, FETCH_CACHE_TTL)),
            host_slots: tokio::sync::Mutex::new(HashMap::new()), inflight: Arc::new(Semaphore::new(4)),
            max_chars: max_chars.clamp(2_000, 12_000), allow_loopback,
            tinyfish_api_key: None, tinyfish_url: TINYFISH_FETCH_URL.into(),
            firecrawl_enabled: false, firecrawl_api_key: None, firecrawl_url: FIRECRAWL_SCRAPE_URL.into(),
        }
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

    fn has_cloud_extractor(&self) -> bool { self.tinyfish_api_key.is_some() || self.firecrawl_enabled }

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

    async fn get_with_safe_redirects(&self, initial: reqwest::Url) -> Result<(reqwest::Url, reqwest::Response)> {
        let mut cur = initial;
        for _ in 0..=MAX_REDIRECTS {
            self.acquire_host_slot(cur.host_str().unwrap_or("")).await;
            let resp = self.http.get(cur.clone()).send().await.with_context(|| format!("GET {cur}"))?;
            if resp.status().is_redirection() && let Some(loc) = resp.headers().get(reqwest::header::LOCATION).and_then(|v| v.to_str().ok()) {
                let next = cur.join(loc).with_context(|| format!("invalid redirect '{loc}' from {cur}"))?;
                cur = validate_safe_url(next.as_str(), self.allow_loopback).await?;
                continue;
            }
            return Ok((cur, resp));
        }
        Err(anyhow!("too many redirects (>{MAX_REDIRECTS}) fetching {cur}"))
    }

    async fn fetch_local_once(&self, idx: usize, parsed: reqwest::Url, cache_key: String, opts: FetchOptions) -> LocalFetchOutcome {
        let canonical = parsed.to_string();
        let Ok(_permit) = self.inflight.acquire().await else { return LocalFetchOutcome::Err(anyhow!("fetch semaphore closed")); };
        let (final_url, mut resp) = match self.get_with_safe_redirects(parsed).await { Ok(p) => p, Err(e) => return LocalFetchOutcome::Err(e) };
        let final_str = final_url.to_string();
        if !resp.status().is_success() {
            let err = anyhow!("HTTP {} fetching {final_str}", resp.status());
            if should_escalate_to_tinyfish(Some(resp.status().as_u16()), "", "") && self.has_cloud_extractor() {
                return LocalFetchOutcome::Escalate { idx, canonical, cache_key, fallback: Err(err) };
            }
            return LocalFetchOutcome::Err(err);
        }
        let ct = resp.headers().get(reqwest::header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).unwrap_or("").to_ascii_lowercase();
        let (mut raw, mut capped) = (Vec::with_capacity(64 * 1024), false);
        loop {
            match resp.chunk().await {
                Ok(Some(chunk)) => {
                    let rem = MAX_RAW_BYTES.saturating_sub(raw.len());
                    if chunk.len() > rem { raw.extend_from_slice(&chunk[..rem]); capped = true; break; }
                    raw.extend_from_slice(&chunk);
                    if raw.len() >= MAX_RAW_BYTES { capped = true; break; }
                }
                Ok(None) => break,
                Err(e) => return LocalFetchOutcome::Err(anyhow!("read response chunk: {e}")),
            }
        }
        let body = match decode_text_or_binary(&raw, capped) {
            Ok(text) => text,
            Err(detected_mime) => {
                let mime = detected_mime.or_else(|| (!ct.is_empty()).then(|| ct.split(';').next().unwrap_or("").trim().to_string())).unwrap_or_else(|| "application/octet-stream".into());
                let size_str = if capped { format!("{}+", raw.len()) } else { raw.len().to_string() };
                let page = FetchedPage {
                    url: final_str, title: String::new(),
                    markdown: format!("[Non-text binary content: MIME `{mime}`, {size_str} bytes. Local HTML extraction cannot parse binary payloads directly; enable TinyFish or Firecrawl in `mochi setup` -> Search to extract documents (PDF, DOCX, etc.) to Markdown.]"),
                    author: None, published_date: None, rendered: false, provider: None, truncated: false, cached: false,
                };
                if self.has_cloud_extractor() { return LocalFetchOutcome::Escalate { idx, canonical, cache_key, fallback: Ok(page) }; }
                self.cache.lock().put(cache_key, page.clone());
                return LocalFetchOutcome::Done(page);
            }
        };
        drop(raw);
        let is_html = ct.contains("html") || (!ct.contains("xml") && !ct.contains("json") && body.trim_start().starts_with('<'));
        let (title, cleaned) = if is_html && opts.format == TinyFetchFormat::Markdown { extract_readable_markdown(&body, &final_str) } else { (String::new(), body.clone()) };
        let needs_esc = is_html && should_escalate_to_tinyfish(None, &body, &cleaned) && self.has_cloud_extractor();
        let (markdown, truncated) = cap_chars(&cleaned, self.max_chars);
        let page = FetchedPage { url: final_str, title, markdown, author: None, published_date: None, rendered: false, provider: None, truncated, cached: false };
        if needs_esc { return LocalFetchOutcome::Escalate { idx, canonical, cache_key, fallback: Ok(page) }; }
        self.cache.lock().put(cache_key, page.clone());
        LocalFetchOutcome::Done(page)
    }

    pub async fn fetch(&self, raw_url: &str) -> Result<FetchedPage> { self.fetch_with_options(raw_url, FetchOptions::default()).await }

    pub async fn fetch_with_options(&self, raw_url: &str, opts: FetchOptions) -> Result<FetchedPage> {
        let parsed = validate_safe_url(raw_url, self.allow_loopback).await?;
        let canonical = parsed.to_string();
        let cache_key = format!("{}:{}:{}", opts.format.as_str(), opts.render, canonical);
        if let Some(p) = self.cache.lock().get(&cache_key) { return Ok(p.into_cached()); }
        if (opts.render || opts.format != TinyFetchFormat::Markdown) && self.has_cloud_extractor() {
            return self.fetch_via_cloud(vec![CloudFetchJob { idx: 0, canonical, cache_key, fallback: None, last_err: None }], opts)
                .await.pop().map(|(_, r)| r).unwrap_or_else(|| Err(anyhow!("cloud fetch returned no result")));
        }
        match self.fetch_local_once(0, parsed, cache_key, opts).await {
            LocalFetchOutcome::Done(p) => Ok(p),
            LocalFetchOutcome::Err(e) => Err(e),
            LocalFetchOutcome::Escalate { canonical, cache_key, fallback, .. } => {
                self.fetch_via_cloud(vec![CloudFetchJob { idx: 0, canonical, cache_key, fallback: Some(fallback), last_err: None }], opts)
                    .await.pop().map(|(_, r)| r).unwrap_or_else(|| Err(anyhow!("cloud escalation returned no result")))
            }
        }
    }

    pub async fn fetch_batch(&self, raw_urls: &[String], opts: FetchOptions) -> Vec<Result<FetchedPage>> {
        if raw_urls.len() <= 1 {
            return match raw_urls.first() { Some(u) => vec![self.fetch_with_options(u, opts).await], None => Vec::new() };
        }
        let mut out: Vec<Option<Result<FetchedPage>>> = (0..raw_urls.len()).map(|_| None).collect();
        let mut validated = Vec::new();
        for (i, raw) in raw_urls.iter().enumerate() {
            match validate_safe_url(raw, self.allow_loopback).await {
                Ok(parsed) => {
                    let canonical = parsed.to_string();
                    let ck = format!("{}:{}:{}", opts.format.as_str(), opts.render, canonical);
                    if let Some(p) = self.cache.lock().get(&ck) { out[i] = Some(Ok(p.into_cached())); } else { validated.push((i, parsed, canonical, ck)); }
                }
                Err(e) => out[i] = Some(Err(e)),
            }
        }
        if !validated.is_empty() && (opts.render || opts.format != TinyFetchFormat::Markdown) && self.has_cloud_extractor() {
            let jobs = validated.into_iter().map(|(idx, _, canonical, cache_key)| CloudFetchJob { idx, canonical, cache_key, fallback: None, last_err: None }).collect();
            for (idx, res) in self.fetch_via_cloud(jobs, opts).await { out[idx] = Some(res); }
            return out.into_iter().map(|r| r.unwrap_or_else(|| Err(anyhow!("unfilled fetch slot")))).collect();
        }
        let local_results: Vec<(usize, LocalFetchOutcome)> = stream::iter(validated)
            .map(|(idx, parsed, _, ck)| async move { (idx, self.fetch_local_once(idx, parsed, ck, opts).await) })
            .buffer_unordered(4).collect().await;
        let mut escalated = Vec::new();
        for (idx, outcome) in local_results {
            match outcome {
                LocalFetchOutcome::Done(p) => out[idx] = Some(Ok(p)),
                LocalFetchOutcome::Err(e) => out[idx] = Some(Err(e)),
                LocalFetchOutcome::Escalate { idx, canonical, cache_key, fallback } => {
                    escalated.push(CloudFetchJob { idx, canonical, cache_key, fallback: Some(fallback), last_err: None });
                }
            }
        }
        if !escalated.is_empty() {
            for (idx, res) in self.fetch_via_cloud(escalated, opts).await { out[idx] = Some(res); }
        }
        out.into_iter().map(|r| r.unwrap_or_else(|| Err(anyhow!("unfilled fetch slot")))).collect()
    }

    async fn fetch_via_cloud(&self, mut remaining: Vec<CloudFetchJob>, opts: FetchOptions) -> Vec<(usize, Result<FetchedPage>)> {
        let mut resolved = HashMap::with_capacity(remaining.len());
        if !remaining.is_empty() && let Some(tf_key) = &self.tinyfish_api_key {
            let urls: Vec<String> = remaining.iter().map(|j| j.canonical.clone()).collect();
            match fetch_tinyfish_batch(crate::fs_util::shared_http(), &self.tinyfish_url, tf_key, &urls, opts.format).await {
                Ok(batch) => {
                    let mut by_url: HashMap<String, TinyFetchItem> = batch.results.into_iter().map(|it| (it.url.clone(), it)).collect();
                    let err_by_url: HashMap<String, String> = batch.errors.into_iter().collect();
                    let mut next = Vec::new();
                    for mut job in remaining {
                        if let Some(it) = by_url.remove(&job.canonical) && !infer::get(it.content.as_bytes()).is_some_and(|k| k.matcher_type() != infer::MatcherType::Text) {
                            resolved.insert(job.idx, Ok(self.cache_and_build_cloud(&job.cache_key, it.final_url, it.title, it.author, it.published_date, it.format, it.content, "tinyfish")));
                        } else {
                            let err = err_by_url.get(&job.canonical).cloned().unwrap_or_else(|| "missing or binary response from TinyFish".into());
                            job.last_err = Some(format!("TinyFish fetch failed for {}: {err}", job.canonical));
                            next.push(job);
                        }
                    }
                    remaining = next;
                }
                Err(e) => { let msg = format!("{e}"); for j in &mut remaining { j.last_err = Some(msg.clone()); } }
            }
        }
        if !remaining.is_empty() && self.firecrawl_enabled {
            let (fc_key, fc_url) = (self.firecrawl_api_key.clone(), self.firecrawl_url.clone());
            let scraped: Vec<_> = stream::iter(remaining).map(|job| {
                let (fc_key, fc_url) = (fc_key.clone(), fc_url.clone());
                async move { let r = scrape_firecrawl(crate::fs_util::shared_http(), &fc_url, fc_key.as_deref(), &job.canonical, opts.format).await; (job, r) }
            }).buffer_unordered(4).collect().await;
            let mut next = Vec::new();
            for (mut job, res) in scraped {
                match res {
                    Ok(it) => { resolved.insert(job.idx, Ok(self.cache_and_build_cloud(&job.cache_key, it.final_url, it.title, it.author, it.published_date, it.format, it.content, "firecrawl"))); }
                    Err(e) => { job.last_err = Some(job.last_err.map_or_else(|| format!("{e}"), |p| format!("{p}; {e}"))); next.push(job); }
                }
            }
            remaining = next;
        }
        for job in remaining {
            let res = match job.fallback {
                Some(Ok(p)) => { self.cache.lock().put(job.cache_key, p.clone()); Ok(p) }
                Some(Err(e)) => Err(e),
                None => Err(anyhow!("{}", job.last_err.unwrap_or_else(|| format!("Cloud fetch failed for {}", job.canonical)))),
            };
            resolved.insert(job.idx, res);
        }
        let mut out: Vec<_> = resolved.into_iter().collect();
        out.sort_by_key(|(idx, _)| *idx);
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn cache_and_build_cloud(&self, cache_key: &str, url: String, title: String, author: Option<String>, published_date: Option<String>, format: TinyFetchFormat, content: String, provider: &'static str) -> FetchedPage {
        let body = if format == TinyFetchFormat::Markdown { collapse_blank_lines(&content) } else { content };
        let (markdown, truncated) = cap_chars(&body, self.max_chars);
        let page = FetchedPage { url, title, markdown, author, published_date, rendered: true, provider: Some(provider.into()), truncated, cached: false };
        self.cache.lock().put(cache_key.to_string(), page.clone());
        page
    }
}

pub fn extract_readable_markdown(html: &str, url: &str) -> (String, String) {
    let cfg = ReadabilityCfg { text_mode: TextMode::Markdown, ..Default::default() };
    if let Ok(mut rd) = Readability::new(html, Some(url), Some(cfg)) && let Ok(art) = rd.parse() {
        let md = if art.text_content.trim().len() >= 120 { art.text_content.to_string() }
            else { let s = crate::fs_util::strip_html_fallback(art.content.as_ref()); if s.trim().is_empty() { art.text_content.to_string() } else { s } };
        let compact = collapse_blank_lines(&md);
        if !compact.is_empty() { return (art.title.trim().to_string(), compact); }
    }
    (String::new(), collapse_blank_lines(&crate::fs_util::strip_html_fallback(html)))
}

fn collapse_blank_lines(text: &str) -> String {
    let (mut out, mut blanks) = (String::with_capacity(text.len().min(16_384)), 0usize);
    for line in text.lines() {
        let t = line.trim_end();
        if t.is_empty() { blanks += 1; if blanks <= 1 && !out.is_empty() { out.push('\n'); } }
        else { blanks = 0; out.push_str(t); out.push('\n'); }
    }
    out.trim().to_string()
}

fn cap_chars(s: &str, max_chars: usize) -> (String, bool) {
    match s.char_indices().nth(max_chars) { Some((idx, _)) => (s[..idx].to_string(), true), None => (s.to_string(), false) }
}

pub async fn validate_safe_url(raw: &str, allow_loopback: bool) -> Result<reqwest::Url> {
    let u = reqwest::Url::parse(raw.trim()).with_context(|| format!("invalid URL '{raw}'"))?;
    if !matches!(u.scheme(), "http" | "https") { return Err(anyhow!("blocked non-HTTP(S) URL scheme '{}'", u.scheme())); }
    let host = u.host_str().ok_or_else(|| anyhow!("URL missing host"))?;
    let hl = host.to_ascii_lowercase();
    if hl.ends_with(".local") || hl.ends_with(".internal") || (!allow_loopback && (hl == "localhost" || hl.ends_with(".localhost"))) {
        return Err(anyhow!("SSRF guard blocked local host '{host}'"));
    }
    if let Ok(ip) = host.trim_matches(|c| c == '[' || c == ']').parse::<IpAddr>() {
        if is_blocked_ip(ip, allow_loopback) { return Err(anyhow!("SSRF guard blocked private IP '{ip}'")); }
        return Ok(u);
    }
    let addrs: Vec<SocketAddr> = tokio::net::lookup_host((host, u.port_or_known_default().unwrap_or(80))).await
        .with_context(|| format!("SSRF guard: DNS resolution failed for '{host}'"))?.collect();
    if addrs.is_empty() { return Err(anyhow!("SSRF guard: DNS returned no addresses for '{host}'")); }
    for addr in addrs {
        if is_blocked_ip(addr.ip(), allow_loopback) { return Err(anyhow!("SSRF guard blocked private resolved IP '{}' for '{host}'", addr.ip())); }
    }
    Ok(u)
}

fn is_blocked_ip(ip: IpAddr, allow_loopback: bool) -> bool {
    is_private_ip(ip) && !(allow_loopback && ip.is_loopback())
}

fn non_global_v4_nets() -> &'static [Ipv4Net] {
    static NETS: OnceLock<Vec<Ipv4Net>> = OnceLock::new();
    NETS.get_or_init(|| ["0.0.0.0/8", "10.0.0.0/8", "100.64.0.0/10", "127.0.0.0/8", "169.254.0.0/16", "172.16.0.0/12", "192.0.0.0/24", "192.0.2.0/24", "192.168.0.0/16", "198.18.0.0/15", "198.51.100.0/24", "203.0.113.0/24", "224.0.0.0/4", "240.0.0.0/4"].iter().map(|s| s.parse().unwrap()).collect())
}

fn non_global_v6_nets() -> &'static [Ipv6Net] {
    static NETS: OnceLock<Vec<Ipv6Net>> = OnceLock::new();
    NETS.get_or_init(|| ["::/128", "::1/128", "64:ff9b::/96", "100::/64", "fc00::/7", "fe80::/10", "ff00::/8"].iter().map(|s| s.parse().unwrap()).collect())
}

pub fn is_private_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_private_v4(v4),
        IpAddr::V6(v6) => v6.to_ipv4_mapped().map_or_else(|| non_global_v6_nets().iter().any(|n| n.contains(&v6)), is_private_v4),
    }
}

fn is_private_v4(ip: Ipv4Addr) -> bool { non_global_v4_nets().iter().any(|n| n.contains(&ip)) }
