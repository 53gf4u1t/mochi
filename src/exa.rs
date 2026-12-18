use crate::{tinyfish::check_http_json, web_search::{SearchHit, strip_tracking_params}};
use anyhow::{Context, Result};
use reqwest::Client;
use serde_json::{Value, json};
use std::collections::HashSet;

pub const EXA_SEARCH_URL: &str = "https://api.exa.ai/search";
pub const EXA_EXCLUSIVE_CATEGORIES: [&str; 5] = ["research paper", "company", "people", "personal site", "financial report"];
pub const ALL_SEARCH_CATEGORIES: [&str; 15] = [
    "general", "it", "science", "news", "images", "videos", "music", "files", "social media", "maps",
    "research paper", "company", "people", "personal site", "financial report",
];
const MAX_EXA_RESULTS: usize = 10;
const MAX_HIGHLIGHT_CHARS: usize = 500;

pub fn rustxng_exa_overlay(enabled: bool) -> String {
    if !enabled { return String::new(); }
    "\n[[engines]]\nname = \"exaapi\"\nengine = \"exaapi\"\nshortcut = \"exa\"\n\
     categories = [\"general\", \"web\", \"news\"]\ndisabled = false\nweight = 2.0\ntimeout = 4.0\n\
     search_type = \"lite\"\nresults_per_page = 8\ncontent_mode = \"highlights\"\ncontent_max_characters = 500\n".into()
}

pub fn normalize_exa_category(raw: Option<&str>) -> Option<&'static str> {
    match raw?.trim().to_ascii_lowercase().as_str() {
        "company" | "companies" => Some("company"), "news" => Some("news"), "people" | "person" => Some("people"),
        "research paper" | "research_paper" | "paper" | "papers" | "publication" => Some("research paper"),
        "personal site" | "personal_site" | "blog" => Some("personal site"),
        "financial report" | "financial_report" | "finance" => Some("financial report"),
        _ => None,
    }
}

pub async fn search_exa(http: &Client, endpoint: &str, api_key: &str, query: &str, limit: usize, fresh: bool, exa_category: Option<&str>) -> Result<Vec<SearchHit>> {
    let mut contents = json!({ "highlights": { "maxCharacters": MAX_HIGHLIGHT_CHARS } });
    if fresh { contents["maxAgeHours"] = json!(0); }
    let mut body = json!({ "query": query, "type": if fresh { "auto" } else { "lite" }, "numResults": limit.clamp(1, MAX_EXA_RESULTS), "contents": contents });
    if let Some(cat) = normalize_exa_category(exa_category) { body["category"] = json!(cat); }
    let resp = crate::http_retry::send_with_retries(
        || http.post(endpoint).header("x-api-key", api_key).header("Accept", "application/json").timeout(std::time::Duration::from_secs(20)).json(&body),
        "Exa search", &[1, 2],
    ).await.with_context(|| format!("Exa search request to {endpoint}"))?;
    let val = check_http_json(resp, "Exa").await?;
    let (engine_tag, mut hits, mut seen) = (if fresh { "exa:auto" } else { "exa:lite" }, Vec::new(), HashSet::new());
    for item in val.get("results").and_then(Value::as_array).into_iter().flatten() {
        let Some(raw_url) = item.get("url").and_then(Value::as_str) else { continue; };
        let clean_url = strip_tracking_params(raw_url);
        if !seen.insert(clean_url.clone()) { continue; }
        let title = item.get("title").and_then(Value::as_str).unwrap_or(&clean_url).trim().to_string();
        let raw_snip = item.get("highlights").and_then(Value::as_array).map(|hs| hs.iter().filter_map(Value::as_str).collect::<Vec<_>>().join(" "))
            .or_else(|| item.get("text").and_then(Value::as_str).map(String::from)).unwrap_or_default();
        let snippet = raw_snip.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(360).collect();
        hits.push(SearchHit { title, url: clean_url, snippet, engine: engine_tag.into() });
    }
    Ok(hits)
}
