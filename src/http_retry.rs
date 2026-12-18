use anyhow::{Result, anyhow};
use reqwest::{RequestBuilder, Response};
use serde_json::Value;
use std::time::Duration;

/// 5 spaced retries for transient 5xx / network failures (1+2+4+8+16 = 31s total).
pub const RETRY_BACKOFFS_SECS: [u64; 5] = [1, 2, 4, 8, 16];
/// 6 spaced retries specifically for HTTP 429 rate-limit windows (2+5+10+15+20+20 = 72s > 60s RPM window).
pub const RATE_LIMIT_BACKOFFS_SECS: [u64; 6] = [2, 5, 10, 15, 20, 20];
pub const MAX_API_JSON_BYTES: usize = 4 * 1024 * 1024;
const MAX_RETRY_AFTER_SECS: u64 = 65;

pub fn is_retryable_status(code: u16) -> bool { matches!(code, 408 | 429 | 500 | 502 | 503 | 504 | 520..=529) }
fn jittered(d: Duration) -> Duration {
    let ms = d.as_millis() as u64;
    if ms <= 100 { return d; }
    let spread = (ms / 5).max(1);
    Duration::from_millis(ms.saturating_sub(spread).saturating_add(fastrand::u64(0..=spread * 2)))
}
pub(crate) async fn read_bounded_error_text(mut resp: Response) -> String {
    let mut raw = Vec::with_capacity(2048);
    while let Ok(Some(chunk)) = resp.chunk().await {
        let take = chunk.len().min(8192usize.saturating_sub(raw.len()));
        raw.extend_from_slice(&chunk[..take]);
        if raw.len() >= 8192 { break; }
    }
    String::from_utf8_lossy(&raw).into_owned()
}
pub(crate) async fn read_bounded_bytes(mut resp: Response, max_bytes: usize, label: &str) -> Result<Vec<u8>> {
    let mut raw = Vec::with_capacity(max_bytes.min(16 * 1024));
    while let Some(chunk) = resp.chunk().await.map_err(|e| anyhow!("{label} read body: {e}"))? {
        if raw.len().saturating_add(chunk.len()) > max_bytes {
            return Err(anyhow!("{label} response exceeded {max_bytes} byte limit"));
        }
        raw.extend_from_slice(&chunk);
    }
    Ok(raw)
}
pub(crate) async fn read_bounded_json<T: serde::de::DeserializeOwned>(resp: Response, max_bytes: usize, label: &str) -> Result<T> {
    let bytes = read_bounded_bytes(resp, max_bytes, label).await?;
    serde_json::from_slice(&bytes).map_err(|e| anyhow!("parse {label} JSON: {e}"))
}
pub fn parse_retry_after_secs(raw: &str) -> Option<u64> {
    let s = raw.trim();
    if let Ok(secs) = s.parse::<u64>() { return Some(secs.clamp(1, MAX_RETRY_AFTER_SECS)); }
    let dt = jiff::fmt::rfc2822::parse(s).ok()?;
    let delta = dt.timestamp().as_second().saturating_sub(jiff::Timestamp::now().as_second());
    Some((delta.max(1) as u64).clamp(1, MAX_RETRY_AFTER_SECS))
}
fn retry_delay(resp: &Response, fallback_secs: u64) -> Duration {
    resp.headers().get("retry-after").and_then(|v| v.to_str().ok()).and_then(parse_retry_after_secs)
        .map_or(Duration::from_secs(fallback_secs), Duration::from_secs)
}
/// Detects structured JSON payload-too-large errors wrapped inside a proxy 502/500 body (never bare substring checks).
pub fn is_json_payload_too_large(snippet: &str) -> bool {
    let t = snippet.trim();
    let Some((s, e)) = t.find('{').zip(t.rfind('}')).filter(|(s, e)| e > s) else { return false };
    let Ok(v) = serde_json::from_str::<Value>(&t[s..=e]) else { return false };
    let check_code = |c: Option<&Value>| match c {
        Some(Value::Number(n)) => n.as_u64() == Some(413),
        Some(Value::String(s)) => matches!(s.trim().to_ascii_lowercase().as_str(), "413" | "payload_too_large" | "request_too_large"),
        _ => false,
    };
    if check_code(v.pointer("/error/code")) || check_code(v.pointer("/error/status")) || check_code(v.get("code")) {
        return true;
    }
    // Proxy-wrapped inner JSON error (e.g. FreeLLMApi wrapping `aisense 413: {"error":"Model request exceeds 8192 bytes."}`)
    if let Some(msg) = v.pointer("/error/message").and_then(Value::as_str)
        && let Some(pos) = msg.find(" 413:")
    {
        return msg[pos + 5..].trim_start().starts_with('{');
    }
    false
}

/// Sends an HTTP request with spaced retries on transport errors, 429 (60s RPM budget), 408, and 5xx; non-retryable 4xx returns immediately.
pub async fn send_with_retries<F: FnMut() -> RequestBuilder>(mut make_req: F, label: &str, backoffs: &[u64]) -> Result<Response> {
    let use_default_rl = backoffs == RETRY_BACKOFFS_SECS;
    let mut attempt = 0usize;
    let mut active_backoffs = backoffs;
    loop {
        let max_attempts = active_backoffs.len() + 1;
        let (status_opt, delay, last_err, fatal) = match make_req().send().await {
            Ok(resp) if !is_retryable_status(resp.status().as_u16()) => return Ok(resp),
            Ok(resp) => {
                let code = resp.status().as_u16();
                if code == 429 && use_default_rl { active_backoffs = &RATE_LIMIT_BACKOFFS_SECS; }
                let fallback = active_backoffs.get(attempt).copied().unwrap_or(1);
                let delay = retry_delay(&resp, fallback);
                let snippet = read_bounded_error_text(resp).await;
                let msg = format!("HTTP {code}: {}", extract_provider_message(&snippet));
                let fatal = is_json_payload_too_large(&snippet).then(|| anyhow!("{label} failed ({msg})"));
                (Some(code), delay, msg, fatal)
            }
            Err(e) => {
                let kind = if e.is_timeout() { "timed out" } else if e.is_connect() { "connection failed" } else { "network error" };
                let msg = format!("{kind}: {e}");
                let err = (attempt >= active_backoffs.len()).then(|| anyhow!("{label} {kind} after {max_attempts} attempts: {e}"));
                (None, Duration::from_secs(active_backoffs.get(attempt).copied().unwrap_or(1)), msg, err)
            }
        };
        if let Some(err) = fatal { return Err(err); }
        if attempt >= active_backoffs.len() { return Err(anyhow!("{label} failed after {} attempts ({last_err})", active_backoffs.len() + 1)); }
        let sleep_dur = jittered(delay);
        crate::system_log::emit(None, None, crate::system_log::SystemEventKind::HttpRetry {
            label: label.into(), attempt: attempt + 1, status: status_opt,
            delay_ms: sleep_dur.as_millis() as u64, detail: last_err.chars().take(160).collect(),
        });
        tokio::time::sleep(sleep_dur).await;
        attempt += 1;
    }
}

/// Extracts a clean human-readable message from raw OpenRouter / provider JSON error bodies.
pub fn extract_provider_message(raw: &str) -> String {
    let trimmed = raw.trim();
    if let (Some(start), Some(end)) = (trimmed.find('{'), trimmed.rfind('}')) && end > start
        && let Ok(v) = serde_json::from_str::<Value>(&trimmed[start..=end])
        && let Some(msg) = v.pointer("/error/message").and_then(Value::as_str).or_else(|| v.get("message").and_then(Value::as_str))
    {
        return msg.trim().chars().take(180).collect();
    }
    trimmed.lines().next().unwrap_or("Unexpected error").trim().chars().take(180).collect()
}

fn extract_http_status_code(raw: &str) -> Option<u16> {
    let lo = raw.to_ascii_lowercase();
    for pat in ["http ", "status ", "\"code\":", "\"status\":"] {
        if let Some(pos) = lo.find(pat) {
            let tail = lo[pos + pat.len()..].trim_start_matches([' ', '"']);
            let digits: String = tail.chars().take_while(char::is_ascii_digit).collect();
            if digits.len() == 3 && let Ok(code) = digits.parse::<u16>() && (400..600).contains(&code) {
                return Some(code);
            }
        }
    }
    None
}

/// Structured, human-friendly error model for Mochi's TUI Error Notification Card.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UiError { pub badge: String, pub title: String, pub detail: String, pub hint: String }
impl UiError {
    pub fn from_raw(raw: &str) -> Self {
        let (lo, code) = (raw.to_ascii_lowercase(), extract_http_status_code(raw));
        let any = |ns: &[&str]| ns.iter().any(|n| lo.contains(n));
        let (badge, title, hint) = match code {
            Some(408) => ("TIMEOUT", "Request timed out after retries", "Upstream was slow or unreachable. Check your connection and try again."),
            Some(429) => ("RATE LIMIT", "Provider rate limit reached", "Wait a moment and retry, or switch models in Settings → Profiles (Ctrl+T or /settings)."),
            Some(401 | 403) => ("AUTH", "Provider credentials missing or rejected", "Run `mochi auth login` (or press / → Setup Wizard) to refresh your provider credentials."),
            Some(404) => ("MODEL", "Configured model is unavailable", "Pick an active model in Settings → Profiles (Ctrl+T) or press Ctrl+P → Setup Wizard."),
            Some(500..=504 | 520..=529) => ("UPSTREAM", "Provider temporarily unavailable", "Retried automatically. Try again shortly or switch models."),
            _ if any(&["timed out", "timeout"]) => ("TIMEOUT", "Request timed out after retries", "Upstream was slow or unreachable. Check your connection and try again."),
            _ if any(&["connection failed", "network error", "dns error", "error sending request"]) => ("NETWORK", "Couldn't reach provider after retries", "Check internet/proxy access, then resend your message."),
            _ if any(&["rate-limit", "rate limit", "too many requests"]) => ("RATE LIMIT", "Provider rate limit reached", "Wait a moment and retry, or switch models in Settings → Profiles (Ctrl+T or /settings)."),
            _ if any(&["api key", "openrouter_api_key", "opencode_api_key", "freellmapi_api_key", "credential", "signed out", "oauth"]) => ("AUTH", "Provider credentials missing or rejected", "Run `mochi auth login` (or press / → Setup Wizard) to refresh your provider credentials."),
            _ if lo.contains("unavailable for free") || (lo.contains("model") && lo.contains("not found")) => ("MODEL", "Configured model is unavailable", "Pick an active model in Settings → Profiles (Ctrl+T) or press Ctrl+P → Setup Wizard."),
            _ => ("ERROR", "Something went wrong", "Press Esc to dismiss and continue."),
        };
        Self { badge: badge.into(), title: title.into(), detail: extract_provider_message(raw), hint: hint.into() }
    }
}
