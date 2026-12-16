use crate::{tinyfish::{TinyFetchFormat, non_empty_str, push_search_hits}, web_search::SearchHit};
use anyhow::{Context, Result, anyhow};
use reqwest::Client;
use serde_json::{Value, json};
use std::{collections::HashSet, time::Duration};

pub const FIRECRAWL_SEARCH_URL: &str = "https://api.firecrawl.dev/v2/search";
pub const FIRECRAWL_SCRAPE_URL: &str = "https://api.firecrawl.dev/v2/scrape";
const MAX_FIRECRAWL_BODY_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Clone, Default)]
pub struct FirecrawlSearchOptions<'a> { pub sources: Option<&'a [&'a str]>, pub tbs: Option<&'a str>, pub location: Option<&'a str>, pub country: Option<&'a str>, pub limit: usize }
#[derive(Debug, Clone)]
pub struct FirecrawlScrapeItem {
    pub url: String, pub final_url: String, pub title: String, pub description: Option<String>,
    pub author: Option<String>, pub published_date: Option<String>, pub format: TinyFetchFormat, pub content: String,
}

async fn post_firecrawl(http: &Client, endpoint: &str, api_key: Option<&str>, payload: &Value, kind: &str, timeout_secs: u64) -> Result<Value> {
    let key = api_key.map(str::trim).filter(|s| !s.is_empty());
    let mut resp = crate::http_retry::send_with_retries(
        || {
            let rb = http.post(endpoint).header("Accept", "application/json").timeout(Duration::from_secs(timeout_secs));
            match key { Some(k) => rb.header("Authorization", format!("Bearer {k}")), None => rb }.json(payload)
        },
        &format!("Firecrawl {kind}"), &[1, 2],
    ).await.with_context(|| format!("Firecrawl {kind} request to {endpoint}"))?;
    let (status, mut raw) = (resp.status(), Vec::with_capacity(16 * 1024));
    while let Some(chunk) = resp.chunk().await.context("read Firecrawl response chunk")? {
        if raw.len().saturating_add(chunk.len()) > MAX_FIRECRAWL_BODY_BYTES { return Err(anyhow!("Firecrawl response exceeded {MAX_FIRECRAWL_BODY_BYTES} byte safety limit")); }
        raw.extend_from_slice(&chunk);
    }
    if !status.is_success() { return Err(anyhow!("Firecrawl {kind} HTTP {status}: {}", String::from_utf8_lossy(&raw).chars().take(240).collect::<String>())); }
    serde_json::from_slice(&raw).with_context(|| format!("parse Firecrawl {kind} JSON"))
}

pub async fn search_firecrawl(http: &Client, endpoint: &str, api_key: Option<&str>, query: &str, opts: &FirecrawlSearchOptions<'_>) -> Result<Vec<SearchHit>> {
    let cap = opts.limit.clamp(1, 10);
    let mut payload = json!({ "query": query, "limit": cap });
    if let Some(obj) = payload.as_object_mut() {
        if let Some(srcs) = opts.sources.filter(|s| !s.is_empty()) { obj.insert("sources".into(), json!(srcs)); }
        if let Some(tbs) = opts.tbs.map(str::trim).filter(|s| !s.is_empty()) { obj.insert("tbs".into(), json!(tbs)); }
        if let Some(country) = opts.country.map(str::trim).filter(|s| !s.is_empty()) { obj.insert("country".into(), json!(country)); }
        else if let Some(loc) = opts.location.map(str::trim).filter(|s| !s.is_empty()) {
            if loc.len() == 2 && loc.chars().all(|c| c.is_ascii_alphabetic()) { obj.insert("country".into(), json!(loc.to_ascii_uppercase())); }
            else { obj.insert("location".into(), json!(loc)); }
        }
    }
    let val = post_firecrawl(http, endpoint, api_key, &payload, "search", 15).await?;
    if val.get("success").and_then(Value::as_bool) == Some(false) {
        return Err(anyhow!("Firecrawl search failed: {}", val.get("error").and_then(Value::as_str).unwrap_or("request failed")));
    }
    let (mut seen, mut hits, prefer_news) = (HashSet::new(), Vec::new(), opts.sources.is_some_and(|s| s.first() == Some(&"news")));
    let keys = (&["description", "snippet", "markdown"][..], &["source"][..]);
    match val.get("data") {
        Some(Value::Object(obj)) => {
            let (web, news) = (obj.get("web").and_then(Value::as_array).map(Vec::as_slice), obj.get("news").and_then(Value::as_array).map(Vec::as_slice));
            let order = if prefer_news { [(news, "firecrawl:news"), (web, "firecrawl")] } else { [(web, "firecrawl"), (news, "firecrawl:news")] };
            for (arr, eng) in order { push_search_hits(arr, eng, cap, keys, &mut seen, &mut hits); }
        }
        Some(Value::Array(arr)) => push_search_hits(Some(arr.as_slice()), if prefer_news { "firecrawl:news" } else { "firecrawl" }, cap, keys, &mut seen, &mut hits),
        _ => {}
    }
    Ok(hits)
}

pub async fn scrape_firecrawl(http: &Client, endpoint: &str, api_key: Option<&str>, url: &str, format: TinyFetchFormat) -> Result<FirecrawlScrapeItem> {
    let wire_fmt = match format { TinyFetchFormat::Html => "html", TinyFetchFormat::Markdown | TinyFetchFormat::Json => "markdown" };
    let val = post_firecrawl(http, endpoint, api_key, &json!({ "url": url, "formats": [wire_fmt], "onlyMainContent": true }), "scrape", 60).await?;
    if val.get("success").and_then(Value::as_bool) == Some(false) {
        return Err(anyhow!("Firecrawl scrape failed for {url}: {}", val.get("error").and_then(Value::as_str).unwrap_or("scrape failed")));
    }
    let data = val.get("data").unwrap_or(&val);
    let m = |ks| data.get("metadata").and_then(|meta| non_empty_str(meta, ks));
    let (final_url, title) = (m(&["sourceURL", "url"]).unwrap_or(url).to_string(), m(&["title", "ogTitle"]).unwrap_or("").to_string());
    let (description, author, published_date) = (m(&["description", "ogDescription"]).map(str::to_string), m(&["author"]).map(str::to_string), m(&["publishedTime", "modifiedTime"]).map(str::to_string));
    let content_keys: &[&str] = match format { TinyFetchFormat::Html => &["html", "rawHtml", "markdown"], TinyFetchFormat::Markdown | TinyFetchFormat::Json => &["markdown", "html"] };
    let extracted = non_empty_str(data, content_keys).unwrap_or("").to_string();
    if extracted.is_empty() { return Err(anyhow!("Firecrawl scrape returned empty content for {url}")); }
    let content = if format == TinyFetchFormat::Json {
        serde_json::to_string_pretty(&json!({ "url": url, "final_url": final_url, "title": title, "description": description, "author": author, "published_date": published_date, "markdown": extracted })).unwrap_or(extracted)
    } else { extracted };
    Ok(FirecrawlScrapeItem { url: url.to_string(), final_url, title, description, author, published_date, format, content })
}
