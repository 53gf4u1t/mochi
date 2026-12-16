use crate::tinyfish::TinyFetchFormat;
use crate::web_search::{SearchHit, strip_tracking_params};
use anyhow::{Context, Result, anyhow};
use reqwest::{Client, RequestBuilder};
use serde_json::{Value, json};
use std::collections::HashSet;
use std::time::Duration;

pub const FIRECRAWL_SEARCH_URL: &str = "https://api.firecrawl.dev/v2/search";
pub const FIRECRAWL_SCRAPE_URL: &str = "https://api.firecrawl.dev/v2/scrape";
const MAX_FIRECRAWL_BODY_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Clone, Default)]
pub struct FirecrawlSearchOptions<'a> {
    pub sources: Option<&'a [&'a str]>, // e.g. ["web"], ["news"]
    pub tbs: Option<&'a str>,           // e.g. "qdr:w" for fresh results
    pub location: Option<&'a str>,      // e.g. "San Francisco,California,United States"
    pub country: Option<&'a str>,       // ISO 3166-1 alpha-2, e.g. "US"
    pub limit: usize,
}

#[derive(Debug, Clone)]
pub struct FirecrawlScrapeItem {
    pub url: String,
    pub final_url: String,
    pub title: String,
    pub description: Option<String>,
    pub author: Option<String>,
    pub published_date: Option<String>,
    pub format: TinyFetchFormat,
    pub content: String,
}

fn apply_optional_auth(rb: RequestBuilder, api_key: Option<&str>) -> RequestBuilder {
    match api_key.map(str::trim).filter(|s| !s.is_empty()) {
        Some(key) => rb.header("Authorization", format!("Bearer {key}")),
        None => rb,
    }
}

async fn read_bounded_bytes(mut resp: reqwest::Response, max_bytes: usize) -> Result<Vec<u8>> {
    let mut buf = Vec::with_capacity(16 * 1024);
    while let Some(chunk) = resp.chunk().await.context("read Firecrawl response chunk")? {
        if buf.len().saturating_add(chunk.len()) > max_bytes {
            return Err(anyhow!("Firecrawl response exceeded {max_bytes} byte safety limit"));
        }
        buf.extend_from_slice(&chunk);
    }
    Ok(buf)
}

/// Firecrawl v2 Search (`POST https://api.firecrawl.dev/v2/search`):
/// supports keyed (`Authorization: Bearer <key>`) and keyless (omitted `Authorization` header) calls,
/// `sources` (`web`/`news`), `tbs` freshness filters, `country`/`location`, and parses both v2 nested
/// `data.web` / `data.news` objects and flat `data[]` arrays.
pub async fn search_firecrawl(
    http: &Client,
    endpoint: &str,
    api_key: Option<&str>,
    query: &str,
    opts: &FirecrawlSearchOptions<'_>,
) -> Result<Vec<SearchHit>> {
    let cap = opts.limit.clamp(1, 10);
    let mut payload = json!({
        "query": query,
        "limit": cap,
    });
    if let Some(obj) = payload.as_object_mut() {
        if let Some(srcs) = opts.sources.filter(|s| !s.is_empty()) {
            obj.insert("sources".into(), json!(srcs));
        }
        if let Some(tbs) = opts.tbs.map(str::trim).filter(|s| !s.is_empty()) {
            obj.insert("tbs".into(), json!(tbs));
        }
        if let Some(country) = opts.country.map(str::trim).filter(|s| !s.is_empty()) {
            obj.insert("country".into(), json!(country));
        } else if let Some(loc) = opts.location.map(str::trim).filter(|s| !s.is_empty()) {
            if loc.len() == 2 && loc.chars().all(|c| c.is_ascii_alphabetic()) {
                obj.insert("country".into(), json!(loc.to_ascii_uppercase()));
            } else {
                obj.insert("location".into(), json!(loc));
            }
        }
    }

    let resp = crate::http_retry::send_with_retries(
        || {
            apply_optional_auth(
                http.post(endpoint)
                    .header("Accept", "application/json")
                    .timeout(Duration::from_secs(15)),
                api_key,
            )
            .json(&payload)
        },
        "Firecrawl search",
        &[1, 2],
    )
    .await
    .with_context(|| format!("Firecrawl search request to {endpoint}"))?;

    let status = resp.status();
    let raw = read_bounded_bytes(resp, MAX_FIRECRAWL_BODY_BYTES).await?;
    if !status.is_success() {
        let snippet: String = String::from_utf8_lossy(&raw).chars().take(240).collect();
        return Err(anyhow!("Firecrawl search HTTP {status}: {snippet}"));
    }

    let val: Value = serde_json::from_slice(&raw).context("parse Firecrawl search JSON")?;
    if val.get("success").and_then(Value::as_bool) == Some(false) {
        let msg = val.get("error").and_then(Value::as_str).unwrap_or("request failed");
        return Err(anyhow!("Firecrawl search failed: {msg}"));
    }

    let mut seen = HashSet::new();
    let mut hits = Vec::new();
    let push_items = |arr: Option<&Vec<Value>>, engine: &str, seen: &mut HashSet<String>, hits: &mut Vec<SearchHit>| {
        let Some(items) = arr else { return; };
        for item in items {
            if hits.len() >= cap { break; }
            let Some(raw_url) = item.get("url").or_else(|| item.get("link")).and_then(Value::as_str) else { continue; };
            let clean = strip_tracking_params(raw_url);
            if !seen.insert(clean.trim_end_matches('/').to_ascii_lowercase()) { continue; }
            let title = item.get("title").and_then(Value::as_str).unwrap_or(raw_url).trim().to_string();
            let raw_snip = item
                .get("description")
                .or_else(|| item.get("snippet"))
                .or_else(|| item.get("markdown"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let mut meta_prefix = String::new();
            if let Some(src) = item.get("source").and_then(Value::as_str).filter(|s| !s.trim().is_empty()) {
                meta_prefix.push_str(src.trim());
            }
            if let Some(date) = item.get("date").and_then(Value::as_str).filter(|s| !s.trim().is_empty()) {
                if !meta_prefix.is_empty() { meta_prefix.push_str(" · "); }
                meta_prefix.push_str(date.trim());
            }
            let body: String = raw_snip.split_whitespace().collect::<Vec<_>>().join(" ");
            let combined = if meta_prefix.is_empty() {
                body
            } else if body.is_empty() {
                meta_prefix
            } else {
                format!("[{meta_prefix}] {body}")
            };
            let snippet: String = combined.chars().take(320).collect();
            hits.push(SearchHit { title, url: clean, snippet, engine: engine.into() });
        }
    };

    let prefer_news = opts.sources.is_some_and(|s| s.first() == Some(&"news"));
    match val.get("data") {
        Some(Value::Object(obj)) => {
            let web = obj.get("web").and_then(Value::as_array);
            let news = obj.get("news").and_then(Value::as_array);
            if prefer_news {
                push_items(news, "firecrawl:news", &mut seen, &mut hits);
                push_items(web, "firecrawl", &mut seen, &mut hits);
            } else {
                push_items(web, "firecrawl", &mut seen, &mut hits);
                push_items(news, "firecrawl:news", &mut seen, &mut hits);
            }
        }
        Some(Value::Array(arr)) => {
            let engine = if prefer_news { "firecrawl:news" } else { "firecrawl" };
            push_items(Some(arr), engine, &mut seen, &mut hits);
        }
        _ => {}
    }

    Ok(hits)
}

/// Firecrawl v2 Scrape (`POST https://api.firecrawl.dev/v2/scrape`):
/// renders JS SPAs and natively extracts PDF/DOCX/HTML documents to clean Markdown or HTML.
/// Supports keyed (`Authorization: Bearer <key>`) and keyless (omitted `Authorization` header) calls.
pub async fn scrape_firecrawl(
    http: &Client,
    endpoint: &str,
    api_key: Option<&str>,
    url: &str,
    format: TinyFetchFormat,
) -> Result<FirecrawlScrapeItem> {
    let wire_fmt = match format {
        TinyFetchFormat::Html => "html",
        TinyFetchFormat::Markdown | TinyFetchFormat::Json => "markdown",
    };
    let payload = json!({
        "url": url,
        "formats": [wire_fmt],
        "onlyMainContent": true,
    });

    let resp = crate::http_retry::send_with_retries(
        || {
            apply_optional_auth(
                http.post(endpoint)
                    .header("Accept", "application/json")
                    .timeout(Duration::from_secs(60)),
                api_key,
            )
            .json(&payload)
        },
        "Firecrawl scrape",
        &[1, 2],
    )
    .await
    .with_context(|| format!("Firecrawl scrape request to {endpoint}"))?;

    let status = resp.status();
    let raw = read_bounded_bytes(resp, MAX_FIRECRAWL_BODY_BYTES).await?;
    if !status.is_success() {
        let snippet: String = String::from_utf8_lossy(&raw).chars().take(240).collect();
        return Err(anyhow!("Firecrawl scrape HTTP {status}: {snippet}"));
    }

    let val: Value = serde_json::from_slice(&raw).context("parse Firecrawl scrape JSON")?;
    if val.get("success").and_then(Value::as_bool) == Some(false) {
        let msg = val.get("error").and_then(Value::as_str).unwrap_or("scrape failed");
        return Err(anyhow!("Firecrawl scrape failed for {url}: {msg}"));
    }

    let data = val.get("data").unwrap_or(&val);
    let meta = data.get("metadata");
    let final_url = meta
        .and_then(|m| m.get("sourceURL").or_else(|| m.get("url")))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(url)
        .to_string();
    let title = meta
        .and_then(|m| m.get("title").or_else(|| m.get("ogTitle")))
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    let description = meta
        .and_then(|m| m.get("description").or_else(|| m.get("ogDescription")))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let author = meta
        .and_then(|m| m.get("author"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let published_date = meta
        .and_then(|m| m.get("publishedTime").or_else(|| m.get("modifiedTime")))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let extracted = match format {
        TinyFetchFormat::Html => data
            .get("html")
            .or_else(|| data.get("rawHtml"))
            .or_else(|| data.get("markdown"))
            .and_then(Value::as_str),
        TinyFetchFormat::Markdown | TinyFetchFormat::Json => data
            .get("markdown")
            .or_else(|| data.get("html"))
            .and_then(Value::as_str),
    }
    .unwrap_or("")
    .trim()
    .to_string();

    if extracted.is_empty() {
        return Err(anyhow!("Firecrawl scrape returned empty content for {url}"));
    }

    let content = if format == TinyFetchFormat::Json {
        serde_json::to_string_pretty(&json!({
            "url": url,
            "final_url": final_url,
            "title": title,
            "description": description,
            "author": author,
            "published_date": published_date,
            "markdown": extracted,
        }))
        .unwrap_or(extracted)
    } else {
        extracted
    };

    Ok(FirecrawlScrapeItem {
        url: url.to_string(),
        final_url,
        title,
        description,
        author,
        published_date,
        format,
        content,
    })
}
