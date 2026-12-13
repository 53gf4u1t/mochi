use anyhow::{Context, Result, anyhow};
use reqwest::Client;
use serde_json::{Value, json};
use crate::web_search::SearchHit;

pub const EXA_SEARCH_URL: &str = "https://api.exa.ai/search";
pub const EXA_EXCLUSIVE_CATEGORIES: [&str; 5] = [
    "research paper", "company", "people", "personal site", "financial report",
];
pub const ALL_SEARCH_CATEGORIES: [&str; 15] = [
    "general", "it", "science", "news", "images", "videos", "music", "files", "social media", "maps",
    "research paper", "company", "people", "personal site", "financial report",
];
const MAX_EXA_RESULTS: usize = 10; // <= 10 avoids Exa's +$1/1k extra-results surcharge
const MAX_HIGHLIGHT_CHARS: usize = 500;

/// Returns the RustXNG `settings.toml` `[[engines]]` overlay enabling Exa `lite`
/// fused alongside RustXNG's free engines (API key is injected via `EXA_API_KEY` env, never plaintext TOML).
pub fn rustxng_exa_overlay(enabled: bool) -> String {
    if !enabled { return String::new(); }
    "\n[[engines]]\nname = \"exaapi\"\nengine = \"exaapi\"\nshortcut = \"exa\"\n\
     categories = [\"general\", \"web\", \"news\"]\n\
     disabled = false\nweight = 2.0\ntimeout = 4.0\n\
     search_type = \"lite\"\nresults_per_page = 8\n\
     content_mode = \"highlights\"\ncontent_max_characters = 500\n".into()
}

pub fn normalize_exa_category(raw: Option<&str>) -> Option<&'static str> {
    let norm = raw?.trim().to_ascii_lowercase();
    match norm.as_str() {
        "company" | "companies" => Some("company"),
        "research paper" | "research_paper" | "paper" | "papers" | "publication" => Some("research paper"),
        "news" => Some("news"),
        "people" | "person" => Some("people"),
        "personal site" | "personal_site" | "blog" => Some("personal site"),
        "financial report" | "financial_report" | "finance" => Some("financial report"),
        _ => None,
    }
}

/// Direct Exa `/search` call (strictly `/search` only — never `/answer` or `deep`).
/// Uses `lite` by default (~$4/1k, ~200ms) and upgrades to `auto` + `maxAgeHours=0` only when `fresh = true`.
/// Always caps `numResults <= 10` and requests `highlights` only (no summary surcharge).
pub async fn search_exa(
    http: &Client,
    endpoint: &str,
    api_key: &str,
    query: &str,
    limit: usize,
    fresh: bool,
    exa_category: Option<&str>,
) -> Result<Vec<SearchHit>> {
    let search_type = if fresh { "auto" } else { "lite" };
    let num_results = limit.clamp(1, MAX_EXA_RESULTS);
    let mut contents = json!({ "highlights": { "maxCharacters": MAX_HIGHLIGHT_CHARS } });
    if fresh {
        contents["maxAgeHours"] = json!(0);
    }
    let mut body = json!({
        "query": query,
        "type": search_type,
        "numResults": num_results,
        "contents": contents,
    });
    if let Some(cat) = normalize_exa_category(exa_category) {
        body["category"] = json!(cat);
    }
    let resp = crate::http_retry::send_with_retries(
        || http.post(endpoint).header("x-api-key", api_key).header("Accept", "application/json").json(&body),
        "Exa search",
        &[1, 2],
    ).await.with_context(|| format!("Exa search request to {endpoint}"))?;
    if !resp.status().is_success() {
        let code = resp.status();
        let err_txt = resp.text().await.unwrap_or_default();
        return Err(anyhow!("Exa HTTP {code}: {}", err_txt.chars().take(240).collect::<String>()));
    }
    let val: Value = resp.json().await.context("parse Exa search JSON")?;
    let engine_tag = if fresh { "exa:auto" } else { "exa:lite" };
    let mut hits = Vec::new();
    let mut seen = std::collections::HashSet::new();
    if let Some(arr) = val.get("results").and_then(Value::as_array) {
        for item in arr {
            let Some(raw_url) = item.get("url").and_then(Value::as_str) else { continue; };
            let clean_url = crate::web_search::strip_tracking_params(raw_url);
            if !seen.insert(clean_url.clone()) { continue; }
            let title = item.get("title").and_then(Value::as_str).unwrap_or(&clean_url).trim().to_string();
            let snippet = item.get("highlights").and_then(Value::as_array)
                .map(|hs| hs.iter().filter_map(Value::as_str).collect::<Vec<_>>().join(" "))
                .or_else(|| item.get("text").and_then(Value::as_str).map(String::from))
                .unwrap_or_default();
            let snippet: String = snippet.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(360).collect();
            hits.push(SearchHit { title, url: clean_url, snippet, engine: engine_tag.into() });
        }
    }
    Ok(hits)
}
