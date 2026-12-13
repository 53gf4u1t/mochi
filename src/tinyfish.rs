use crate::web_search::{SearchHit, strip_tracking_params};
use anyhow::{Context, Result, anyhow};
use reqwest::Client;
use serde_json::{Value, json};
use std::collections::HashSet;
use std::time::Duration;

pub const TINYFISH_SEARCH_URL: &str = "https://api.search.tinyfish.ai";
pub const TINYFISH_FETCH_URL: &str = "https://api.fetch.tinyfish.ai";
pub const MAX_TINYFISH_BATCH_URLS: usize = 10;

#[derive(Debug, Clone, Default)]
pub struct TinySearchOptions<'a> {
    pub domain_type: Option<&'a str>, // "web" | "news" | "research_paper"
    pub location: Option<&'a str>,    // e.g. "US"
    pub language: Option<&'a str>,    // e.g. "en"
    pub page: Option<usize>,          // 0..=10
    pub limit: usize,
}

#[derive(Debug, Clone)]
pub struct TinySearchResult {
    pub hits: Vec<SearchHit>,
    pub knowledge_graph: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TinyFetchFormat {
    #[default]
    Markdown,
    Html,
    Json,
}

impl TinyFetchFormat {
    pub fn as_str(self) -> &'static str {
        match self { Self::Markdown => "markdown", Self::Html => "html", Self::Json => "json" }
    }
    pub fn parse(raw: Option<&str>) -> Self {
        match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
            Some("html") => Self::Html,
            Some("json") => Self::Json,
            _ => Self::Markdown,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TinyFetchItem {
    pub url: String,
    pub final_url: String,
    pub title: String,
    pub description: Option<String>,
    pub author: Option<String>,
    pub published_date: Option<String>,
    pub format: TinyFetchFormat,
    pub content: String,
}

#[derive(Debug, Clone, Default)]
pub struct TinyFetchBatch {
    pub results: Vec<TinyFetchItem>,
    pub errors: Vec<(String, String)>,
}

/// Full TinyFish Search (`GET https://api.search.tinyfish.ai`):
/// supports `query`, `domain_type` (`web|news|research_paper`), `location`, `language`, `page` (`0..=10`), `num`,
/// and captures organic `results[]`, `news[]` (with publisher/date), and `knowledge_graph`.
pub async fn search_tinyfish(
    http: &Client,
    endpoint: &str,
    api_key: &str,
    query: &str,
    opts: &TinySearchOptions<'_>,
) -> Result<TinySearchResult> {
    let cap = opts.limit.clamp(1, 10);
    let num_s = cap.to_string();
    let page_s = opts.page.map(|p| p.min(10).to_string());
    let mut params: Vec<(&str, &str)> = vec![("query", query), ("num", num_s.as_str())];
    if let Some(dt) = opts.domain_type.filter(|s| !s.trim().is_empty()) { params.push(("domain_type", dt)); }
    if let Some(loc) = opts.location.filter(|s| !s.trim().is_empty()) { params.push(("location", loc)); }
    if let Some(lang) = opts.language.filter(|s| !s.trim().is_empty()) { params.push(("language", lang)); }
    if let Some(ref p) = page_s { params.push(("page", p.as_str())); }

    let url = reqwest::Url::parse_with_params(endpoint, &params)
        .with_context(|| format!("build TinyFish search URL from {endpoint}"))?;
    let resp = http.get(url)
        .header("X-API-Key", api_key)
        .header("Accept", "application/json")
        .timeout(Duration::from_secs(12))
        .send().await.with_context(|| format!("TinyFish search request to {endpoint}"))?;
    if !resp.status().is_success() {
        let code = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(anyhow!("TinyFish search HTTP {code}: {}", body.chars().take(240).collect::<String>()));
    }
    let val: Value = resp.json().await.context("parse TinyFish search JSON")?;
    let mut seen = HashSet::new();
    let mut hits = Vec::new();
    let prefer_news = opts.domain_type == Some("news");

    let push_items = |arr: Option<&Vec<Value>>, engine_default: &str, seen: &mut HashSet<String>, hits: &mut Vec<SearchHit>| {
        let Some(items) = arr else { return; };
        for item in items {
            if hits.len() >= cap { break; }
            let Some(raw_url) = item.get("url").or_else(|| item.get("link")).and_then(Value::as_str) else { continue; };
            let clean = strip_tracking_params(raw_url);
            if !seen.insert(clean.trim_end_matches('/').to_ascii_lowercase()) { continue; }
            let title = item.get("title").and_then(Value::as_str).unwrap_or(raw_url).trim().to_string();
            let raw_snip = item.get("snippet")
                .or_else(|| item.get("description"))
                .or_else(|| item.get("content"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let mut meta_prefix = String::new();
            if let Some(pub_name) = item.get("publisher").or_else(|| item.get("site_name")).and_then(Value::as_str).filter(|s| !s.trim().is_empty()) {
                meta_prefix.push_str(pub_name.trim());
            }
            if let Some(date) = item.get("date").and_then(Value::as_str).filter(|s| !s.trim().is_empty()) {
                if !meta_prefix.is_empty() { meta_prefix.push_str(" · "); }
                meta_prefix.push_str(date.trim());
            }
            let body: String = raw_snip.split_whitespace().collect::<Vec<_>>().join(" ");
            let combined = if meta_prefix.is_empty() { body } else if body.is_empty() { meta_prefix } else { format!("[{meta_prefix}] {body}") };
            let snippet: String = combined.chars().take(320).collect();
            hits.push(SearchHit { title, url: clean, snippet, engine: engine_default.into() });
        }
    };

    let primary = val.get("results").or_else(|| val.get("data")).or_else(|| val.get("items")).and_then(Value::as_array);
    let news = val.get("news").and_then(Value::as_array);
    if prefer_news {
        push_items(news, "tinyfish:news", &mut seen, &mut hits);
        push_items(primary, "tinyfish", &mut seen, &mut hits);
    } else {
        push_items(primary, "tinyfish", &mut seen, &mut hits);
        push_items(news, "tinyfish:news", &mut seen, &mut hits);
    }

    let knowledge_graph = parse_knowledge_graph(val.get("knowledge_graph"));
    Ok(TinySearchResult { hits, knowledge_graph })
}

fn parse_knowledge_graph(kg: Option<&Value>) -> Option<String> {
    let obj = kg?.as_object()?;
    let title = obj.get("title").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty())?;
    let kind = obj.get("type").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty());
    let desc = obj.get("description").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty());
    let mut out = match kind { Some(k) => format!("{title} ({k})"), None => title.to_string() };
    if let Some(d) = desc { out.push_str(&format!(" — {d}")); }
    if let Some(attrs) = obj.get("attributes").and_then(Value::as_object) {
        let pairs: Vec<String> = attrs.iter().take(5).filter_map(|(k, v)| {
            let vs = match v { Value::String(s) => s.trim().to_string(), Value::Number(n) => n.to_string(), Value::Bool(b) => b.to_string(), _ => return None };
            (!vs.is_empty()).then(|| format!("{k}: {vs}"))
        }).collect();
        if !pairs.is_empty() { out.push_str(&format!(" [{}]", pairs.join(" · "))); }
    }
    Some(out.chars().take(420).collect())
}

/// Full TinyFish Batch Fetch (`POST https://api.fetch.tinyfish.ai`):
/// processes up to 10 URLs in parallel per request with selectable `format` (`markdown|html|json`),
/// preserving `final_url`, `title`, `description`, `author`, `published_date`, and isolated per-URL `errors[]`.
pub async fn fetch_tinyfish_batch(
    http: &Client,
    endpoint: &str,
    api_key: &str,
    urls: &[String],
    format: TinyFetchFormat,
) -> Result<TinyFetchBatch> {
    if urls.is_empty() { return Ok(TinyFetchBatch::default()); }
    let mut batch = TinyFetchBatch::default();
    for chunk in urls.chunks(MAX_TINYFISH_BATCH_URLS) {
        let body_json = json!({ "urls": chunk, "format": format.as_str() });
        let resp = crate::http_retry::send_with_retries(
            || http.post(endpoint).header("X-API-Key", api_key).header("Accept", "application/json").timeout(Duration::from_secs(120)).json(&body_json),
            "TinyFish fetch",
            &[1, 2],
        ).await.with_context(|| format!("TinyFish fetch request to {endpoint}"))?;
        if !resp.status().is_success() {
            let code = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(anyhow!("TinyFish fetch HTTP {code}: {}", body.chars().take(240).collect::<String>()));
        }
        let val: Value = resp.json().await.context("parse TinyFish fetch JSON")?;
        if let Some(errs) = val.get("errors").and_then(Value::as_array) {
            for e in errs {
                let u = e.get("url").and_then(Value::as_str).unwrap_or("").to_string();
                let msg = e.get("error").and_then(Value::as_str).unwrap_or("fetch_error").to_string();
                let status = e.get("status").and_then(Value::as_u64).map(|s| format!(" (HTTP {s})")).unwrap_or_default();
                batch.errors.push((u, format!("{msg}{status}")));
            }
        }
        let items: Vec<&Value> = val.get("results").and_then(Value::as_array)
            .or_else(|| val.get("data").and_then(Value::as_array))
            .map(|a| a.iter().collect())
            .unwrap_or_else(|| if val.is_object() && (val.get("text").is_some() || val.get("markdown").is_some()) { vec![&val] } else { Vec::new() });
        for entry in items {
            let orig_url = entry.get("url").and_then(Value::as_str).unwrap_or_else(|| chunk.first().map(String::as_str).unwrap_or("")).to_string();
            let final_url = entry.get("final_url").and_then(Value::as_str).filter(|s| !s.is_empty()).unwrap_or(&orig_url).to_string();
            let title = entry.get("title").and_then(Value::as_str).unwrap_or("").trim().to_string();
            let description = entry.get("description").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
            let author = entry.get("author").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
            let published_date = entry.get("published_date").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
            let payload = entry.get("text").or_else(|| entry.get("markdown")).or_else(|| entry.get("content"));
            let content = match payload {
                Some(Value::String(s)) => s.trim().to_string(),
                Some(other) if !other.is_null() => serde_json::to_string_pretty(other).unwrap_or_default(),
                _ => String::new(),
            };
            if content.is_empty() {
                batch.errors.push((orig_url, "empty_content".into()));
                continue;
            }
            batch.results.push(TinyFetchItem { url: orig_url, final_url, title, description, author, published_date, format, content });
        }
    }
    Ok(batch)
}

/// Detects when a fast local HTTP fetch hit Cloudflare/anti-bot blocks or an unrendered JS SPA shell
/// using zero-allocation `aho_corasick` matching (no 1.5 MB lowercased copy).
pub fn should_escalate_to_tinyfish(status: Option<u16>, raw_html: &str, extracted_md: &str) -> bool {
    if let Some(code) = status && matches!(code, 403 | 429 | 503) {
        return true;
    }
    if extracted_md.trim().len() >= 200 { return false; }
    static AC: std::sync::OnceLock<aho_corasick::AhoCorasick> = std::sync::OnceLock::new();
    let ac = AC.get_or_init(|| {
        aho_corasick::AhoCorasickBuilder::new()
            .ascii_case_insensitive(true)
            .build([
                "just a moment",
                "enable javascript",
                "cf-browser-verification",
                "attention required",
                "id=\"root\"",
                "id=\"app\"",
                "__next_data__",
                "<noscript>",
            ])
            .expect("valid static patterns")
    });
    ac.is_match(raw_html)
}
