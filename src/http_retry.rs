use anyhow::{Result, anyhow};
use reqwest::{RequestBuilder, Response};
use serde_json::Value;
use std::time::Duration;

/// 6 spaced retries after the initial attempt (2+4+8+15+20+25 = 74s total, spanning a full 60s RPM cooldown).
pub const RETRY_BACKOFFS_SECS: [u64; 6] = [2, 4, 8, 15, 20, 25];
const MAX_RETRY_AFTER_SECS: u64 = 65;

pub fn is_retryable_status(code: u16) -> bool { matches!(code, 408 | 429 | 500 | 502 | 503 | 504 | 520..=529) }
pub fn is_transient_router_cooldown_404(body: &str) -> bool {
    let lo = body.to_ascii_lowercase();
    lo.contains("rate-limited or on cooldown") || lo.contains("soonest reset")
}
pub fn extract_reset_hint_secs(body: &str) -> Option<u64> {
    let lo = body.to_ascii_lowercase();
    ["soonest reset", "retry in", "try again in"].iter().find_map(|pat| {
        let tail = lo[lo.find(pat)? + pat.len()..].trim_start_matches(|c: char| c.is_ascii_whitespace() || matches!(c, '~' | ':' | '='));
        let digits: String = tail.chars().take_while(char::is_ascii_digit).collect();
        let n = digits.parse::<u64>().ok()?;
        let secs = if tail[digits.len()..].starts_with('m') { n.saturating_mul(60) } else { n };
        Some(secs.clamp(1, MAX_RETRY_AFTER_SECS))
    })
}
fn jittered(d: Duration) -> Duration {
    let ms = d.as_millis() as u64;
    if ms <= 100 { return d; }
    let spread = (ms / 5).max(1);
    Duration::from_millis(ms.saturating_sub(spread).saturating_add(fastrand::u64(0..=spread * 2)))
}
async fn read_bounded_error_text(mut resp: Response) -> String {
    let mut raw = Vec::with_capacity(2048);
    while let Ok(Some(chunk)) = resp.chunk().await {
        let take = chunk.len().min(8192usize.saturating_sub(raw.len()));
        raw.extend_from_slice(&chunk[..take]);
        if raw.len() >= 8192 { break; }
    }
    String::from_utf8_lossy(&raw).into_owned()
}
fn retry_delay(hdr_secs: Option<u64>, snippet: &str, fallback_secs: u64) -> Duration {
    Duration::from_secs(hdr_secs.map(|s| s.clamp(1, MAX_RETRY_AFTER_SECS)).or_else(|| extract_reset_hint_secs(snippet)).unwrap_or(fallback_secs))
}

/// Sends an HTTP request with spaced retries on transport errors, 429, 408, and 5xx; non-retryable 4xx returns immediately.
pub async fn send_with_retries<F: FnMut() -> RequestBuilder>(mut make_req: F, label: &str, backoffs: &[u64]) -> Result<Response> {
    let total = backoffs.len() + 1;
    let mut last_err = String::new();
    for attempt in 0..total {
        let (delay, fatal) = match make_req().send().await {
            Ok(resp) if !is_retryable_status(resp.status().as_u16()) => return Ok(resp),
            Ok(resp) => {
                let code = resp.status().as_u16();
                let hdr_secs = resp.headers().get("retry-after").and_then(|v| v.to_str().ok()).and_then(|s| s.trim().parse::<u64>().ok());
                let snippet = read_bounded_error_text(resp).await;
                let delay = retry_delay(hdr_secs, &snippet, backoffs.get(attempt).copied().unwrap_or(1));
                last_err = format!("HTTP {code}: {}", extract_provider_message(&snippet));
                let lo = snippet.to_ascii_lowercase();
                let is_413 = lo.contains("413") && ["exceeds", "too large", "bytes"].iter().any(|k| lo.contains(k));
                (delay, is_413.then(|| anyhow!("{label} failed ({last_err})")))
            }
            Err(e) => {
                let kind = if e.is_timeout() { "timed out" } else if e.is_connect() { "connection failed" } else { "network error" };
                last_err = format!("{kind}: {e}");
                let err = (attempt >= backoffs.len()).then(|| anyhow!("{label} {kind} after {total} attempts: {e}"));
                (Duration::from_secs(backoffs.get(attempt).copied().unwrap_or(1)), err)
            }
        };
        if let Some(err) = fatal { return Err(err); }
        if attempt < backoffs.len() { tokio::time::sleep(jittered(delay)).await; }
    }
    Err(anyhow!("{label} failed after {total} attempts ({last_err})"))
}

/// Extracts a clean human-readable message from raw OpenRouter / provider JSON error bodies.
pub fn extract_provider_message(raw: &str) -> String {
    let t = raw.trim();
    if let (Some(s), Some(e)) = (t.find('{'), t.rfind('}')) && e > s && let Ok(v) = serde_json::from_str::<Value>(&t[s..=e])
        && let Some(msg) = v.pointer("/error/message").and_then(Value::as_str).or_else(|| v.get("message").and_then(Value::as_str))
    { return msg.trim().chars().take(180).collect(); }
    t.lines().next().unwrap_or("Unexpected error").trim().chars().take(180).collect()
}

/// Structured, human-friendly error model for Mochi's TUI Error Notification Card.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UiError { pub badge: String, pub title: String, pub detail: String, pub hint: String }
impl UiError {
    pub fn from_raw(raw: &str) -> Self {
        let lo = raw.to_ascii_lowercase(); let b = lo.as_bytes();
        let any = |ns: &[&str]| ns.iter().any(|n| lo.contains(n));
        let has_code = |c: &str| lo.match_indices(c).any(|(s, _)| (s == 0 || !b[s - 1].is_ascii_alphanumeric()) && (s + c.len() == b.len() || !b[s + c.len()].is_ascii_alphanumeric()));
        let rules: &[(bool, &str, &str, &str)] = &[
            (any(&["timed out", "timeout"]), "TIMEOUT", "Request timed out after retries", "Upstream was slow or unreachable. Check your connection and try again."),
            (any(&["connection failed", "network error", "dns error", "error sending request"]), "NETWORK", "Couldn't reach provider after retries", "Check internet/proxy access, then resend your message."),
            (has_code("429") || any(&["rate-limit", "rate limit", "too many requests"]), "RATE LIMIT", "Provider rate limit reached", "Wait a moment and retry, or switch models in Settings → Profiles (Ctrl+T or /settings)."),
            (has_code("401") || has_code("403") || any(&["api key", "openrouter_api_key", "opencode_api_key", "freellmapi_api_key", "credential", "signed out", "oauth"]), "AUTH", "Provider credentials missing or rejected", "Run `mochi auth login` (or press / → Setup Wizard) to refresh your provider credentials."),
            (has_code("404") || lo.contains("unavailable for free") || (lo.contains("model") && lo.contains("not found")), "MODEL", "Configured model is unavailable", "Pick an active model in Settings → Profiles (Ctrl+T) or press Ctrl+P → Setup Wizard."),
            (["500", "502", "503", "504"].iter().any(|c| has_code(c)), "UPSTREAM", "Provider temporarily unavailable", "Retried automatically. Try again shortly or switch models."),
        ];
        let (badge, title, hint) = rules.iter().find(|r| r.0).map_or(("ERROR", "Something went wrong", "Press Esc to dismiss and continue."), |&(_, b, t, h)| (b, t, h));
        Self { badge: badge.into(), title: title.into(), detail: extract_provider_message(raw), hint: hint.into() }
    }
}
