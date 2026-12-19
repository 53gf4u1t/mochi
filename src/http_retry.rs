use anyhow::{Result, anyhow};
use reqwest::{RequestBuilder, Response};
use serde_json::Value;
use std::time::Duration;

/// 5 spaced retries for transient 5xx / network failures (1+2+4+8+16 = 31s total).
pub const RETRY_BACKOFFS_SECS: [u64; 5] = [1, 2, 4, 8, 16];
/// Short 2-retry budget for Decision API calls (1+2 = 3s) so outages fast-fail to LLM fallback.
pub const DECISION_RETRY_BACKOFFS_SECS: &[u64] = &[1, 2];
/// 8 spaced retries specifically for HTTP 429 rate-limit windows (covers >60s RPM cooldowns + boundary ticks).
pub const RATE_LIMIT_BACKOFFS_SECS: [u64; 8] = [2, 5, 10, 15, 20, 25, 30, 35];
pub const MAX_API_JSON_BYTES: usize = 4 * 1024 * 1024;
const MAX_RETRY_AFTER_SECS: u64 = 65;
const MAX_TOTAL_RETRY_WAIT_MS: u64 = 150_000;

/// Marker error returned by `send_with_retries` for deterministic client/proxy failures
/// (request-builder errors or proxy-wrapped upstream 4xx) so callers can distinguish them from outages.
#[derive(Debug)]
pub struct NonRetryableHttpError(pub String);
impl std::fmt::Display for NonRetryableHttpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str(&self.0) }
}
impl std::error::Error for NonRetryableHttpError {}

pub fn is_retryable_status(code: u16) -> bool { matches!(code, 408 | 429 | 500 | 502 | 503 | 504 | 520..=529) }
fn jittered(d: Duration) -> Duration {
    let ms = d.as_millis() as u64;
    if ms <= 100 { return d; }
    let spread = (ms / 5).max(1);
    Duration::from_millis(ms.saturating_sub(spread).saturating_add(fastrand::u64(0..=spread * 2)))
}
/// Computes the actual sleep duration. Explicit `Retry-After` headers are a server-enforced minimum floor:
/// never subtract jitter (which causes early wakeups that burn retries before unlock); add a small positive stagger instead.
pub fn compute_retry_sleep(delay: Duration, is_explicit_retry_after: bool) -> Duration {
    if is_explicit_retry_after {
        delay.saturating_add(Duration::from_millis(500 + fastrand::u64(0..=2000)))
    } else {
        jittered(delay)
    }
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
fn retry_delay(resp: &Response, fallback_secs: u64) -> (Duration, bool) {
    match resp.headers().get("retry-after").and_then(|v| v.to_str().ok()).and_then(parse_retry_after_secs) {
        Some(secs) => (Duration::from_secs(secs), true),
        None => (Duration::from_secs(fallback_secs), false),
    }
}
fn parse_json_object(snippet: &str) -> Option<Value> {
    let t = snippet.trim();
    let (s, e) = t.find('{').zip(t.rfind('}')).filter(|(s, e)| e > s)?;
    serde_json::from_str::<Value>(&t[s..=e]).ok()
}

fn extract_json_error_text(v: &Value) -> Option<&str> {
    [
        v.pointer("/error/message").and_then(Value::as_str),
        v.get("error").and_then(Value::as_str),
        v.get("message").and_then(Value::as_str),
        v.get("detail").and_then(Value::as_str),
    ]
    .into_iter()
    .flatten()
    .map(str::trim)
    .find(|s| !s.is_empty())
}

fn is_deterministic_4xx(code: u16) -> bool {
    matches!(code, 400 | 401 | 403 | 404 | 413 | 422)
}

fn extract_structured_status_code(v: &Value) -> Option<u16> {
    for ptr in ["/error/code", "/error/status", "/code", "/status"] {
        match v.pointer(ptr) {
            Some(Value::Number(n)) => {
                if let Some(c) = n.as_u64().and_then(|c| u16::try_from(c).ok()) {
                    return Some(c);
                }
            }
            Some(Value::String(s)) => {
                if let Ok(c) = s.trim().parse::<u16>() {
                    return Some(c);
                }
            }
            _ => {}
        }
    }
    None
}

fn parse_3digit_status(s: &str) -> Option<u16> {
    let digits: String = s.chars().take_while(char::is_ascii_digit).collect();
    if digits.len() == 3 { digits.parse::<u16>().ok() } else { None }
}

fn extract_proxy_wrapped_4xx(msg: &str) -> Option<u16> {
    let lo = msg.to_ascii_lowercase();
    let bytes = lo.as_bytes();
    // 1. Explicit status markers: `http 401`, `status 403`, `status=422`, `status: 400`, `code=401`, `code: 404`
    for pat in ["http ", "status ", "status=", "status:", "code=", "code:"] {
        let mut off = 0;
        while let Some(rel) = lo[off..].find(pat) {
            let start = off + rel + pat.len();
            let tail = lo[start..].trim_start_matches([' ', '"']);
            if let Some(code) = parse_3digit_status(tail) && is_deterministic_4xx(code) {
                return Some(code);
            }
            off = start;
        }
    }
    // 2. Proxy `<upstream> <code>:` form (e.g. `aisense 413: {...}`, `openai 400: invalid`)
    for (i, _) in lo.match_indices(':') {
        if i >= 3 {
            let num_start = i - 3;
            let prev_ok = num_start == 0
                || matches!(bytes[num_start - 1], b' ' | b'\t' | b'(' | b'[' | b',');
            let next_ok = i + 1 == bytes.len()
                || matches!(bytes[i + 1], b' ' | b'\t' | b'{' | b'"');
            if prev_ok
                && next_ok
                && bytes[num_start..i].iter().all(u8::is_ascii_digit)
                && let Ok(code) = lo[num_start..i].parse::<u16>()
                && is_deterministic_4xx(code)
            {
                return Some(code);
            }
        }
    }
    // 3. Embedded inner JSON error object (e.g. `... {"code":400,...}`)
    if let Some(inner) = parse_json_object(msg)
        && let Some(code) = extract_structured_status_code(&inner)
        && is_deterministic_4xx(code)
    {
        return Some(code);
    }
    None
}

/// Detects structured JSON payload-too-large errors wrapped inside a proxy 502/500 body (never bare substring checks).
pub fn is_json_payload_too_large(snippet: &str) -> bool {
    let Some(v) = parse_json_object(snippet) else { return false };
    if extract_structured_status_code(&v) == Some(413) {
        return true;
    }
    for ptr in ["/error/code", "/error/status", "/code"] {
        if let Some(s) = v.pointer(ptr).and_then(Value::as_str)
            && matches!(s.trim().to_ascii_lowercase().as_str(), "payload_too_large" | "request_too_large")
        {
            return true;
        }
    }
    extract_json_error_text(&v).is_some_and(|msg| extract_proxy_wrapped_4xx(msg) == Some(413))
}

/// Detects deterministic upstream 4xx errors (`400|401|403|404|413|422`) wrapped inside a proxy 502/500 body.
pub fn is_non_retryable_proxy_error(snippet: &str) -> bool {
    let Some(v) = parse_json_object(snippet) else { return false };
    if extract_structured_status_code(&v).is_some_and(is_deterministic_4xx) {
        return true;
    }
    for ptr in ["/error/code", "/error/type", "/code", "/type"] {
        if let Some(s) = v.pointer(ptr).and_then(Value::as_str)
            && matches!(
                s.trim().to_ascii_lowercase().as_str(),
                "payload_too_large" | "request_too_large" | "invalid_request_error" | "authentication_error" | "permission_error"
            )
        {
            return true;
        }
    }
    extract_json_error_text(&v).is_some_and(|msg| extract_proxy_wrapped_4xx(msg).is_some())
}

/// Sends an HTTP request with spaced retries on transport errors, 429 (dedicated budget + additive `Retry-After` stagger), 408, and 5xx; non-retryable 4xx, builder errors, and proxy-wrapped deterministic 4xx return immediately.
pub async fn send_with_retries<F: FnMut() -> RequestBuilder>(mut make_req: F, label: &str, backoffs: &[u64]) -> Result<Response> {
    let use_default_rl = backoffs == RETRY_BACKOFFS_SECS;
    let (mut total_attempts, mut other_retries, mut rl_retries, mut total_waited_ms) = (0usize, 0usize, 0usize, 0u64);
    loop {
        total_attempts += 1;
        let (status_opt, delay, is_explicit_ra, last_err, fatal) = match make_req().send().await {
            Ok(resp) if !is_retryable_status(resp.status().as_u16()) => return Ok(resp),
            Ok(resp) => {
                let code = resp.status().as_u16();
                let fallback = if code == 429 && use_default_rl {
                    RATE_LIMIT_BACKOFFS_SECS.get(rl_retries).copied().unwrap_or(20)
                } else {
                    backoffs.get(other_retries).copied().unwrap_or(1)
                };
                let (delay, is_explicit_ra) = retry_delay(&resp, fallback);
                let snippet = read_bounded_error_text(resp).await;
                let msg = format!("HTTP {code}: {}", extract_provider_message(&snippet));
                let fatal = is_non_retryable_proxy_error(&snippet)
                    .then(|| anyhow::Error::new(NonRetryableHttpError(format!("{label} failed ({msg})"))));
                (Some(code), delay, is_explicit_ra, msg, fatal)
            }
            Err(e) => {
                if e.is_builder() {
                    return Err(anyhow::Error::new(NonRetryableHttpError(format!("{label} invalid request: {e}"))));
                }
                let kind = if e.is_timeout() { "timed out" } else if e.is_connect() { "connection failed" } else { "network error" };
                let msg = format!("{kind}: {e}");
                let fallback = backoffs.get(other_retries).copied().unwrap_or(1);
                let err = (other_retries >= backoffs.len()).then(|| anyhow!("{label} {kind} after {total_attempts} attempts: {e}"));
                (None, Duration::from_secs(fallback), false, msg, err)
            }
        };
        if let Some(err) = fatal { return Err(err); }
        let sleep_dur = compute_retry_sleep(delay, is_explicit_ra);
        let next_wait = total_waited_ms.saturating_add(sleep_dur.as_millis() as u64);
        if next_wait > MAX_TOTAL_RETRY_WAIT_MS {
            return Err(anyhow!("{label} failed after {total_attempts} attempts ({last_err})"));
        }
        let is_rl = status_opt == Some(429) && use_default_rl;
        if is_rl {
            if rl_retries >= RATE_LIMIT_BACKOFFS_SECS.len() {
                return Err(anyhow!("{label} failed after {total_attempts} attempts ({last_err})"));
            }
            rl_retries += 1;
        } else {
            if other_retries >= backoffs.len() {
                return Err(anyhow!("{label} failed after {total_attempts} attempts ({last_err})"));
            }
            other_retries += 1;
        }
        total_waited_ms = next_wait;
        crate::system_log::emit(None, None, crate::system_log::SystemEventKind::HttpRetry {
            label: label.into(), attempt: total_attempts, status: status_opt,
            delay_ms: sleep_dur.as_millis() as u64, detail: last_err.chars().take(160).collect(),
        });
        tokio::time::sleep(sleep_dur).await;
    }
}

/// Extracts a clean human-readable message from raw OpenRouter / provider JSON error bodies.
pub fn extract_provider_message(raw: &str) -> String {
    if let Some(v) = parse_json_object(raw)
        && let Some(msg) = extract_json_error_text(&v)
    {
        return msg.chars().take(180).collect();
    }
    raw.trim().lines().next().unwrap_or("Unexpected error").trim().chars().take(180).collect()
}

fn extract_http_status_code(raw: &str) -> Option<u16> {
    let lo = raw.to_ascii_lowercase();
    for pat in ["http ", "status ", "\"code\":", "\"status\":"] {
        if let Some(pos) = lo.find(pat) {
            let tail = lo[pos + pat.len()..].trim_start_matches([' ', '"']);
            if let Some(code) = parse_3digit_status(tail) && (400..600).contains(&code) {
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
