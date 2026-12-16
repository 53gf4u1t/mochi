use std::time::Duration;
use anyhow::{Result, anyhow};
use reqwest::{RequestBuilder, Response};
use serde_json::Value;

/// 5 spaced retries after the initial attempt (1s -> 2s -> 4s -> 8s -> 16s = 31s total backoff).
pub const RETRY_BACKOFFS_SECS: [u64; 5] = [1, 2, 4, 8, 16];
const MAX_RETRY_AFTER_SECS: u64 = 20;

pub fn is_retryable_status(code: u16) -> bool {
    matches!(code, 408 | 429 | 500 | 502 | 503 | 504 | 520..=529)
}

fn jittered(d: Duration) -> Duration {
    let ms = d.as_millis() as u64;
    if ms <= 100 { return d; }
    // +/- 20% jitter via `fastrand` to avoid synchronized retry storms across parallel workers.
    let spread = (ms / 5).max(1);
    let offset = fastrand::u64(0..=spread * 2);
    Duration::from_millis(ms.saturating_sub(spread).saturating_add(offset))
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

fn retry_delay(resp: Option<&Response>, fallback_secs: u64) -> Duration {
    if let Some(secs) = resp
        .and_then(|r| r.headers().get("retry-after"))
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<u64>().ok())
    {
        return Duration::from_secs(secs.clamp(1, MAX_RETRY_AFTER_SECS));
    }
    Duration::from_secs(fallback_secs)
}

/// Sends an HTTP request with up to `backoffs.len()` spaced retries on timeouts, transport errors,
/// rate limits (HTTP 429), and transient upstream failures (408 / 5xx). Non-retryable 4xx responses
/// are returned immediately so callers can handle auth/schema errors without waiting.
pub async fn send_with_retries<F>(
    mut make_req: F,
    label: &str,
    backoffs: &[u64],
) -> Result<Response>
where
    F: FnMut() -> RequestBuilder,
{
    let total_attempts = backoffs.len() + 1;
    let mut last_err = String::new();
    for attempt in 0..total_attempts {
        match make_req().send().await {
            Ok(resp) => {
                let code = resp.status().as_u16();
                if !is_retryable_status(code) {
                    return Ok(resp);
                }
                let delay = retry_delay(Some(&resp), backoffs.get(attempt).copied().unwrap_or(1));
                let snippet = read_bounded_error_text(resp).await;
                let msg = extract_provider_message(&snippet);
                last_err = format!("HTTP {code}: {msg}");
                // Proxy-wrapped deterministic 413 payload-size errors will never succeed on retry.
                let lo = snippet.to_ascii_lowercase();
                if lo.contains("413") && (lo.contains("exceeds") || lo.contains("too large") || lo.contains("bytes")) {
                    return Err(anyhow!("{label} failed ({last_err})"));
                }
                if attempt < backoffs.len() {
                    tokio::time::sleep(jittered(delay)).await;
                    continue;
                }
                return Err(anyhow!(
                    "{label} failed after {total_attempts} attempts ({last_err})"
                ));
            }
            Err(e) => {
                let kind = if e.is_timeout() { "timed out" } else if e.is_connect() { "connection failed" } else { "network error" };
                last_err = format!("{kind}: {e}");
                if attempt < backoffs.len() {
                    tokio::time::sleep(jittered(Duration::from_secs(backoffs[attempt]))).await;
                    continue;
                }
                return Err(anyhow!(
                    "{label} {kind} after {total_attempts} attempts: {e}"
                ));
            }
        }
    }
    Err(anyhow!("{label} failed after {total_attempts} attempts ({last_err})"))
}

/// Extracts a clean human-readable message from raw OpenRouter / provider JSON error bodies.
pub fn extract_provider_message(raw: &str) -> String {
    let trimmed = raw.trim();
    if let (Some(start), Some(end)) = (trimmed.find('{'), trimmed.rfind('}'))
        && end > start
        && let Ok(v) = serde_json::from_str::<Value>(&trimmed[start..=end])
        && let Some(msg) = v.pointer("/error/message").and_then(Value::as_str)
            .or_else(|| v.get("message").and_then(Value::as_str))
    {
        return msg.trim().chars().take(180).collect();
    }
    trimmed.lines().next().unwrap_or("Unexpected error").trim().chars().take(180).collect()
}

/// Structured, human-friendly error model for Mochi's TUI Error Notification Card.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UiError {
    pub badge: String,
    pub title: String,
    pub detail: String,
    pub hint: String,
}

impl UiError {
    pub fn from_raw(raw: &str) -> Self {
        let lo = raw.to_ascii_lowercase();
        let clean = extract_provider_message(raw);
        let has_code = |code: &str| {
            let bytes = lo.as_bytes();
            let mut start = 0;
            while let Some(pos) = lo[start..].find(code) {
                let abs = start + pos;
                let end = abs + code.len();
                let before_ok = abs == 0 || !bytes[abs - 1].is_ascii_alphanumeric();
                let after_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
                if before_ok && after_ok { return true; }
                start = abs + 1;
            }
            false
        };
        if lo.contains("timed out") || lo.contains("timeout") {
            return Self {
                badge: "TIMEOUT".into(),
                title: "Request timed out after retries".into(),
                detail: clean,
                hint: "Upstream was slow or unreachable. Check your connection and try again.".into(),
            };
        }
        if lo.contains("connection failed") || lo.contains("network error") || lo.contains("dns error") || lo.contains("error sending request") {
            return Self {
                badge: "NETWORK".into(),
                title: "Couldn't reach provider after retries".into(),
                detail: clean,
                hint: "Check internet/proxy access, then resend your message.".into(),
            };
        }
        if has_code("429") || lo.contains("rate-limit") || lo.contains("rate limit") || lo.contains("too many requests") {
            return Self {
                badge: "RATE LIMIT".into(),
                title: "Provider rate limit reached".into(),
                detail: clean,
                hint: "Wait a moment and retry, or switch models in Settings → Profiles (Ctrl+T or /settings).".into(),
            };
        }
        if has_code("401") || has_code("403") || lo.contains("api key") || lo.contains("openrouter_api_key") || lo.contains("opencode_api_key") || lo.contains("freellmapi_api_key") || lo.contains("credential") || lo.contains("signed out") || lo.contains("oauth") {
            return Self {
                badge: "AUTH".into(),
                title: "Provider credentials missing or rejected".into(),
                detail: clean,
                hint: "Run `mochi auth login` (or press / → Setup Wizard) to refresh your provider credentials.".into(),
            };
        }
        if has_code("404") || lo.contains("unavailable for free") || (lo.contains("model") && lo.contains("not found")) {
            return Self {
                badge: "MODEL".into(),
                title: "Configured model is unavailable".into(),
                detail: clean,
                hint: "Pick an active model in Settings → Profiles (Ctrl+T) or press Ctrl+P → Setup Wizard.".into(),
            };
        }
        if has_code("500") || has_code("502") || has_code("503") || has_code("504") {
            return Self {
                badge: "UPSTREAM".into(),
                title: "Provider temporarily unavailable".into(),
                detail: clean,
                hint: "Retried 5 times automatically. Try again shortly or switch models.".into(),
            };
        }
        Self {
            badge: "ERROR".into(),
            title: "Something went wrong".into(),
            detail: clean,
            hint: "Press Esc to dismiss and continue.".into(),
        }
    }
}
