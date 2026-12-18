use crate::web_search::{SearchHit, strip_tracking_params};
use anyhow::{Context, Result, anyhow};
use reqwest::Client;
use serde_json::{Value, json};
use std::{collections::HashSet, time::Duration};

pub const TINYFISH_SEARCH_URL: &str = "https://api.search.tinyfish.ai";
pub const TINYFISH_FETCH_URL: &str = "https://api.fetch.tinyfish.ai";
pub const MAX_TINYFISH_BATCH_URLS: usize = 10;

#[derive(Debug, Clone, Default)]
pub struct TinySearchOptions<'a> { pub domain_type: Option<&'a str>, pub location: Option<&'a str>, pub language: Option<&'a str>, pub page: Option<usize>, pub limit: usize }
#[derive(Debug, Clone)]
pub struct TinySearchResult { pub hits: Vec<SearchHit>, pub knowledge_graph: Option<String> }
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TinyFetchFormat { #[default] Markdown, Html, Json }
impl TinyFetchFormat {
    pub fn as_str(self) -> &'static str { match self { Self::Markdown => "markdown", Self::Html => "html", Self::Json => "json" } }
    pub fn parse(raw: Option<&str>) -> Self { match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() { Some("html") => Self::Html, Some("json") => Self::Json, _ => Self::Markdown } }
}
#[derive(Debug, Clone)]
pub struct TinyFetchItem {
    pub url: String, pub final_url: String, pub title: String, pub description: Option<String>,
    pub author: Option<String>, pub published_date: Option<String>, pub format: TinyFetchFormat, pub content: String,
}
#[derive(Debug, Clone, Default)]
pub struct TinyFetchBatch { pub results: Vec<TinyFetchItem>, pub errors: Vec<(String, String)> }

pub(crate) fn non_empty_str<'a>(val: &'a Value, keys: &[&str]) -> Option<&'a str> {
    keys.iter().find_map(|k| val.get(*k).and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()))
}
pub(crate) async fn check_http_json(resp: reqwest::Response, label: &str) -> Result<Value> {
    if !resp.status().is_success() {
        let (code, body) = (resp.status(), crate::http_retry::read_bounded_error_text(resp).await);
        return Err(anyhow!("{label} HTTP {code}: {}", body.chars().take(240).collect::<String>()));
    }
    crate::http_retry::read_bounded_json(resp, crate::http_retry::MAX_API_JSON_BYTES, label).await
}
pub(crate) fn push_search_hits(arr: Option<&[Value]>, engine: &str, cap: usize, keys: (&[&str], &[&str]), seen: &mut HashSet<String>, hits: &mut Vec<SearchHit>) {
    for item in arr.into_iter().flatten() {
        if hits.len() >= cap { break; }
        let Some(raw_url) = item.get("url").or_else(|| item.get("link")).and_then(Value::as_str) else { continue; };
        let clean = strip_tracking_params(raw_url);
        if !seen.insert(clean.trim_end_matches('/').to_ascii_lowercase()) { continue; }
        let title = item.get("title").and_then(Value::as_str).unwrap_or(raw_url).trim().to_string();
        let raw_snip = keys.0.iter().find_map(|k| item.get(*k).and_then(Value::as_str)).unwrap_or("");
        let mut meta = non_empty_str(item, keys.1).unwrap_or("").to_string();
        if let Some(date) = non_empty_str(item, &["date"]) { if !meta.is_empty() { meta.push_str(" · "); } meta.push_str(date); }
        let body = raw_snip.split_whitespace().collect::<Vec<_>>().join(" ");
        let combined = if meta.is_empty() { body } else if body.is_empty() { meta } else { format!("[{meta}] {body}") };
        hits.push(SearchHit { title, url: clean, snippet: combined.chars().take(320).collect(), engine: engine.into() });
    }
}

pub async fn search_tinyfish(http: &Client, endpoint: &str, api_key: &str, query: &str, opts: &TinySearchOptions<'_>) -> Result<TinySearchResult> {
    let cap = opts.limit.clamp(1, 10);
    let (num_s, page_s) = (cap.to_string(), opts.page.map(|p| p.min(10).to_string()));
    let mut params: Vec<(&str, &str)> = vec![("query", query), ("num", num_s.as_str())];
    for (k, v) in [("domain_type", opts.domain_type), ("location", opts.location), ("language", opts.language)] { if let Some(val) = v.filter(|s| !s.trim().is_empty()) { params.push((k, val)); } }
    if let Some(ref p) = page_s { params.push(("page", p.as_str())); }
    let url = reqwest::Url::parse_with_params(endpoint, &params).with_context(|| format!("build TinyFish search URL from {endpoint}"))?;
    let resp = crate::http_retry::send_with_retries(
        || http.get(url.clone()).header("X-API-Key", api_key).header("Accept", "application/json").timeout(Duration::from_secs(12)),
        "TinyFish search", &[1, 2],
    ).await.with_context(|| format!("TinyFish search request to {endpoint}"))?;
    let val = check_http_json(resp, "TinyFish search").await?;
    let (mut seen, mut hits) = (HashSet::new(), Vec::new());
    let (primary, news) = (val.get("results").or_else(|| val.get("data")).or_else(|| val.get("items")).and_then(Value::as_array).map(Vec::as_slice), val.get("news").and_then(Value::as_array).map(Vec::as_slice));
    let keys = (&["snippet", "description", "content"][..], &["publisher", "site_name"][..]);
    let order = if opts.domain_type == Some("news") { [(news, "tinyfish:news"), (primary, "tinyfish")] } else { [(primary, "tinyfish"), (news, "tinyfish:news")] };
    for (arr, eng) in order { push_search_hits(arr, eng, cap, keys, &mut seen, &mut hits); }
    Ok(TinySearchResult { hits, knowledge_graph: parse_knowledge_graph(val.get("knowledge_graph")) })
}

fn parse_knowledge_graph(kg: Option<&Value>) -> Option<String> {
    let (val, obj) = (kg?, kg?.as_object()?);
    let title = non_empty_str(val, &["title"])?;
    let mut out = match non_empty_str(val, &["type"]) { Some(k) => format!("{title} ({k})"), None => title.to_string() };
    if let Some(d) = non_empty_str(val, &["description"]) { out.push_str(&format!(" — {d}")); }
    if let Some(attrs) = obj.get("attributes").and_then(Value::as_object) {
        let pairs: Vec<String> = attrs.iter().take(5).filter_map(|(k, v)| {
            let vs = match v { Value::String(s) => s.trim().to_string(), Value::Number(n) => n.to_string(), Value::Bool(b) => b.to_string(), _ => return None };
            (!vs.is_empty()).then(|| format!("{k}: {vs}"))
        }).collect();
        if !pairs.is_empty() { out.push_str(&format!(" [{}]", pairs.join(" · "))); }
    }
    Some(out.chars().take(420).collect())
}

pub async fn fetch_tinyfish_batch(http: &Client, endpoint: &str, api_key: &str, urls: &[String], format: TinyFetchFormat) -> Result<TinyFetchBatch> {
    let mut batch = TinyFetchBatch::default();
    for chunk in urls.chunks(MAX_TINYFISH_BATCH_URLS) {
        let body_json = json!({ "urls": chunk, "format": format.as_str() });
        let resp = crate::http_retry::send_with_retries(|| http.post(endpoint).header("X-API-Key", api_key).header("Accept", "application/json").timeout(Duration::from_secs(120)).json(&body_json), "TinyFish fetch", &[1, 2])
            .await.with_context(|| format!("TinyFish fetch request to {endpoint}"))?;
        let val = check_http_json(resp, "TinyFish fetch").await?;
        for e in val.get("errors").and_then(Value::as_array).into_iter().flatten() {
            let (u, msg) = (e.get("url").and_then(Value::as_str).unwrap_or("").to_string(), e.get("error").and_then(Value::as_str).unwrap_or("fetch_error"));
            let status = e.get("status").and_then(Value::as_u64).map(|s| format!(" (HTTP {s})")).unwrap_or_default();
            batch.errors.push((u, format!("{msg}{status}")));
        }
        let items: Vec<&Value> = val.get("results").or_else(|| val.get("data")).and_then(Value::as_array).map(|a| a.iter().collect())
            .unwrap_or_else(|| if val.is_object() && (val.get("text").is_some() || val.get("markdown").is_some()) { vec![&val] } else { Vec::new() });
        for entry in items {
            let orig_url = entry.get("url").and_then(Value::as_str).unwrap_or_else(|| chunk.first().map(String::as_str).unwrap_or("")).to_string();
            let final_url = entry.get("final_url").and_then(Value::as_str).filter(|s| !s.is_empty()).unwrap_or(&orig_url).to_string();
            let title = entry.get("title").and_then(Value::as_str).unwrap_or("").trim().to_string();
            let content = match entry.get("text").or_else(|| entry.get("markdown")).or_else(|| entry.get("content")) {
                Some(Value::String(s)) => s.trim().to_string(), Some(other) if !other.is_null() => serde_json::to_string_pretty(other).unwrap_or_default(), _ => String::new(),
            };
            if content.is_empty() { batch.errors.push((orig_url, "empty_content".into())); continue; }
            batch.results.push(TinyFetchItem {
                url: orig_url, final_url, title, format, content, description: non_empty_str(entry, &["description"]).map(str::to_string),
                author: non_empty_str(entry, &["author"]).map(str::to_string), published_date: non_empty_str(entry, &["published_date"]).map(str::to_string),
            });
        }
    }
    Ok(batch)
}

pub fn should_escalate_to_tinyfish(status: Option<u16>, raw_html: &str, extracted_md: &str) -> bool {
    if let Some(code) = status && matches!(code, 403 | 429 | 503) { return true; }
    if extracted_md.trim().len() >= 200 { return false; }
    static AC: std::sync::OnceLock<aho_corasick::AhoCorasick> = std::sync::OnceLock::new();
    AC.get_or_init(|| aho_corasick::AhoCorasickBuilder::new().ascii_case_insensitive(true)
        .build(["just a moment", "enable javascript", "cf-browser-verification", "attention required", "id=\"root\"", "id=\"app\"", "__next_data__", "<noscript>"])
        .expect("valid static patterns")).is_match(raw_html)
}
