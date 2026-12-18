//! Provider credentials and OpenCode Console OAuth (`auth.json` beside `config.json`, `0600`).
//! OpenCode's CLI store is not reused: refresh tokens rotate on use and sharing them signs out the other client.

use crate::fs_util::{atomic_write_private, shared_http};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{collections::BTreeMap, fmt, path::{Path, PathBuf}, sync::{Arc, atomic::{AtomicBool, Ordering}}, time::{Duration, Instant}};
use tokio::sync::Mutex;

pub const DEFAULT_OPENCODE_AUTH_SERVER: &str = "https://opencode.ai/console";
pub const OPENCODE_OAUTH_ENV: &str = "MOCHI_DEV_OVERRIDE_ENABLE_OPENCODE_OAUTH";
const OPENCODE_OAUTH_CLIENT_ID: &str = "opencode-cli";
const DEVICE_GRANT: &str = "urn:ietf:params:oauth:grant-type:device_code";
const REFRESH_MARGIN_MS: u64 = 60_000;

/// OpenCode OAuth is gated behind an explicit developer env toggle.
pub fn opencode_oauth_enabled() -> bool {
    std::env::var(OPENCODE_OAUTH_ENV).is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
}

fn default_server() -> String { DEFAULT_OPENCODE_AUTH_SERVER.into() }
fn default_version() -> u32 { 1 }
fn default_device_expires_in() -> u64 { 900 }
fn default_device_interval() -> u64 { 5 }
fn token_endpoint(server: &str) -> String { format!("{}/auth/device/token", server.trim_end_matches('/')) }
fn expires_at_ms(expires_in: Option<u64>) -> u64 { now_ms().saturating_add(expires_in.unwrap_or(3600).saturating_mul(1000)) }

#[derive(Clone, Serialize, Deserialize)]
pub struct OauthTokens {
    pub access: String, pub refresh: String, pub expires_at: u64,
    #[serde(default = "default_server")] pub server: String,
    #[serde(default, skip_serializing_if = "Option::is_none")] pub account_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")] pub email: Option<String>,
}
impl fmt::Debug for OauthTokens {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OauthTokens").field("access", &"[redacted]").field("refresh", &"[redacted]")
            .field("expires_at", &self.expires_at).field("server", &self.server)
            .field("account_id", &self.account_id).field("email", &self.email).finish()
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum StoredCredential {
    ApiKey { key: String },
    #[serde(rename = "oauth")]
    OAuth(OauthTokens),
}
impl fmt::Debug for StoredCredential {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ApiKey { .. } => f.write_str("ApiKey([redacted])"),
            Self::OAuth(t) => f.debug_tuple("OAuth").field(t).finish(),
        }
    }
}
impl From<&OauthTokens> for StoredCredential { fn from(t: &OauthTokens) -> Self { Self::OAuth(t.clone()) } }
impl StoredCredential {
    pub fn api_key(&self) -> Option<&str> {
        match self { Self::ApiKey { key } => Some(key.as_str()).filter(|k| !k.trim().is_empty()), Self::OAuth(_) => None }
    }
    pub fn oauth_tokens(&self) -> Option<OauthTokens> {
        match self { Self::OAuth(t) => Some(t.clone()), Self::ApiKey { .. } => None }
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub struct AuthStore {
    #[serde(default = "default_version")] pub version: u32,
    #[serde(default)] pub providers: BTreeMap<String, StoredCredential>,
}
impl fmt::Debug for AuthStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AuthStore").field("providers", &self.providers.keys().collect::<Vec<_>>()).finish()
    }
}
impl Default for AuthStore { fn default() -> Self { Self { version: 1, providers: BTreeMap::new() } } }

fn emit_auth(provider: &str, action: &str, ok: bool, detail: &str) {
    crate::system_log::emit(None, None, crate::system_log::SystemEventKind::AuthEvent {
        provider: provider.into(), action: action.into(), ok, detail: detail.into(),
    });
}

impl AuthStore {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if !path.exists() { return Ok(Self::default()); }
        let raw = std::fs::read_to_string(path).with_context(|| format!("read auth store {}", path.display()))?;
        serde_json::from_str(&raw).context("parse auth store JSON")
    }
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        atomic_write_private(path.as_ref(), serde_json::to_string_pretty(self)?)
    }
    pub fn api_key(&self, provider: &str) -> Option<String> {
        self.providers.get(provider).and_then(StoredCredential::api_key).map(str::trim).filter(|k| !k.is_empty()).map(str::to_string)
    }
    pub fn oauth_tokens(&self, provider: &str) -> Option<OauthTokens> {
        self.providers.get(provider).and_then(StoredCredential::oauth_tokens)
    }
    pub fn set_api_key(&mut self, provider: &str, key: String) {
        self.providers.insert(provider.into(), StoredCredential::ApiKey { key });
        emit_auth(provider, "set_api_key", true, "api_key_updated");
    }
    pub fn set_oauth(&mut self, provider: &str, tokens: &OauthTokens) {
        self.providers.insert(provider.into(), StoredCredential::from(tokens));
        emit_auth(provider, "set_oauth", true, "oauth_tokens_updated");
    }
    pub fn remove(&mut self, provider: &str) -> Option<StoredCredential> {
        let removed = self.providers.remove(provider);
        emit_auth(provider, "logout", removed.is_some(), if removed.is_some() { "removed" } else { "not_found" });
        removed
    }
    /// Build the runtime credential for request clients. OAuth is ignored unless gated on.
    pub fn runtime_credential(&self, provider: &str, store_path: impl AsRef<Path>) -> Option<ProviderCredential> {
        match self.providers.get(provider)? {
            StoredCredential::ApiKey { key } => {
                let k = key.trim();
                (!k.is_empty()).then(|| ProviderCredential::ApiKey(k.to_string()))
            }
            StoredCredential::OAuth(t) if provider == "opencode" && opencode_oauth_enabled() => {
                Some(ProviderCredential::OAuth(Arc::new(OAuthSession::new(t.clone(), store_path.as_ref().to_path_buf()))))
            }
            StoredCredential::OAuth(_) => None,
        }
    }
}

#[derive(Clone)]
pub enum ProviderCredential { ApiKey(String), OAuth(Arc<OAuthSession>) }
impl ProviderCredential {
    pub fn api_key(key: impl Into<String>) -> Self { Self::ApiKey(key.into()) }
    pub fn is_oauth(&self) -> bool { matches!(self, Self::OAuth(_)) }
    pub fn summary(&self) -> String {
        match self {
            Self::ApiKey(key) => crate::config::mask_api_key(key),
            Self::OAuth(s) => s.tokens.try_lock().ok()
                .and_then(|t| t.email.as_deref().filter(|e| !e.is_empty()).map(|e| format!("OAuth ({e})")))
                .unwrap_or_else(|| s.summary.clone()),
        }
    }
    pub async fn bearer(&self) -> Result<String> {
        match self { Self::ApiKey(k) => Ok(k.clone()), Self::OAuth(s) => s.bearer(None).await }
    }
    pub async fn force_refresh(&self) -> Result<String> { self.force_refresh_if_unchanged("").await }
    pub async fn force_refresh_if_unchanged(&self, stale_bearer: &str) -> Result<String> {
        match self { Self::ApiKey(k) => Ok(k.clone()), Self::OAuth(s) => s.bearer(Some(stale_bearer)).await }
    }
}

pub struct OAuthSession { tokens: Mutex<OauthTokens>, store_path: PathBuf, http: reqwest::Client, summary: String }
impl OAuthSession {
    pub fn new(tokens: OauthTokens, store_path: PathBuf) -> Self {
        let summary = tokens.email.as_deref().filter(|s| !s.is_empty())
            .map_or_else(|| "OAuth (OpenCode account)".into(), |s| format!("OAuth ({s})"));
        Self { tokens: Mutex::new(tokens), store_path, http: shared_http().clone(), summary }
    }
    async fn bearer(&self, force_if_eq: Option<&str>) -> Result<String> {
        let mut tokens = self.tokens.lock().await;
        let must_force = force_if_eq.is_some_and(|stale| stale.is_empty() || tokens.access == stale);
        if must_force || tokens.expires_at <= now_ms().saturating_add(REFRESH_MARGIN_MS) {
            self.refresh_locked(&mut tokens).await?;
        }
        Ok(tokens.access.clone())
    }
    async fn refresh_locked(&self, tokens: &mut OauthTokens) -> Result<()> {
        let req = json!({ "grant_type": "refresh_token", "refresh_token": tokens.refresh, "client_id": OPENCODE_OAUTH_CLIENT_ID });
        let (status, body) = post_json(&self.http, &token_endpoint(&tokens.server), &req, "refresh OpenCode Console token").await?;
        let parsed = serde_json::from_str::<TokenResponse>(&body).ok();
        if status == reqwest::StatusCode::BAD_REQUEST && parsed.as_ref().and_then(|t| t.error.as_deref()) == Some("invalid_grant") {
            bail!("OpenCode Console session expired. Run `mochi auth login opencode --oauth` to sign in again.");
        }
        if !status.is_success() { bail!("OpenCode Console token refresh failed (HTTP {}): {}", status.as_u16(), body.trim()); }
        let refreshed = parsed.ok_or_else(|| anyhow::anyhow!("parse OpenCode token refresh response"))?;
        let Some(access) = refreshed.access_token.filter(|s| !s.is_empty()) else {
            bail!("OpenCode Console token refresh returned no access token");
        };
        tokens.access = access;
        if let Some(refresh) = refreshed.refresh_token.filter(|s| !s.is_empty()) { tokens.refresh = refresh; }
        tokens.expires_at = expires_at_ms(refreshed.expires_in);
        self.persist(tokens);
        Ok(())
    }
    fn persist(&self, tokens: &OauthTokens) {
        let result = (|| -> Result<()> {
            if let Some(parent) = self.store_path.parent() { std::fs::create_dir_all(parent)?; }
            let lock = std::fs::OpenOptions::new().create(true).read(true).write(true).truncate(false)
                .open(self.store_path.with_extension("lock"))?;
            lock.lock()?;
            let res = AuthStore::load(&self.store_path).and_then(|mut s| { s.set_oauth("opencode", tokens); s.save(&self.store_path) });
            let _ = lock.unlock();
            res
        })();
        if let Err(err) = result { eprintln!("warning: could not persist refreshed OpenCode credentials: {err}"); }
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
struct TokenResponse { access_token: Option<String>, refresh_token: Option<String>, expires_in: Option<u64>, error: Option<String> }

#[derive(Clone, Deserialize)]
pub struct DeviceLogin {
    #[serde(default)] pub verification_uri_complete: String,
    #[serde(default)] pub user_code: String,
    #[serde(default = "default_device_expires_in")] pub expires_in: u64,
    #[serde(default = "default_device_interval")] pub interval: u64,
    #[serde(default)] device_code: String,
    #[serde(skip)] server: String,
}
impl fmt::Debug for DeviceLogin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeviceLogin")
            .field("verification_uri_complete", &self.verification_uri_complete).field("user_code", &self.user_code)
            .field("expires_in", &self.expires_in).field("interval", &self.interval)
            .field("device_code", &"[redacted]").field("server", &self.server).finish()
    }
}
impl DeviceLogin { pub fn token_url(&self) -> String { token_endpoint(&self.server) } }

async fn post_json(http: &reqwest::Client, url: &str, payload: &Value, ctx: &str) -> Result<(reqwest::StatusCode, String)> {
    let resp = crate::http_retry::send_with_retries(
        || http.post(url).timeout(Duration::from_secs(20)).json(payload), ctx, &[1, 2],
    ).await.with_context(|| ctx.to_string())?;
    let status = resp.status();
    let bytes = crate::http_retry::read_bounded_bytes(resp, 256 * 1024, ctx).await?;
    Ok((status, String::from_utf8_lossy(&bytes).into_owned()))
}

/// Start the OpenCode Console device authorization flow.
pub async fn start_device_login(server: Option<&str>) -> Result<DeviceLogin> {
    let server = server.map(str::trim).filter(|s| !s.is_empty()).unwrap_or(DEFAULT_OPENCODE_AUTH_SERVER).trim_end_matches('/').to_string();
    if !server.starts_with("https://") && !server.starts_with("http://") {
        bail!("invalid OpenCode server URL '{server}' (expected an http(s):// URL)");
    }
    let (status, body) = post_json(
        shared_http(), &format!("{server}/auth/device/code"), &json!({ "client_id": OPENCODE_OAUTH_CLIENT_ID }),
        "start OpenCode Console device authorization",
    ).await?;
    if !status.is_success() { bail!("OpenCode Console device authorization failed (HTTP {}): {}", status.as_u16(), body.trim()); }
    let mut device: DeviceLogin = serde_json::from_str(&body).context("parse OpenCode device authorization response")?;
    if [&device.device_code, &device.user_code, &device.verification_uri_complete].iter().any(|s| s.trim().is_empty()) {
        bail!("OpenCode Console returned an incomplete device authorization response");
    }
    let resolved = reqwest::Url::parse(&format!("{server}/")).context("parse OpenCode auth server base URL")?
        .join(device.verification_uri_complete.trim()).context("resolve OpenCode verification URL")?;
    if !matches!(resolved.scheme(), "http" | "https") { bail!("OpenCode Console returned a non-HTTP verification URL"); }
    device.verification_uri_complete = resolved.to_string();
    device.server = server;
    Ok(device)
}

/// Wait for user approval of the device code, then fetch account identity and return tokens.
pub async fn poll_device_login(login: &DeviceLogin, cancel: Option<&AtomicBool>) -> Result<OauthTokens> {
    let (http, mut interval) = (shared_http(), login.interval.max(1));
    let deadline = Instant::now() + Duration::from_secs(login.expires_in.max(1));
    let payload = json!({ "grant_type": DEVICE_GRANT, "device_code": login.device_code, "client_id": OPENCODE_OAUTH_CLIENT_ID });
    loop {
        if cancelled(cancel) { bail!("OpenCode sign-in cancelled"); }
        if Instant::now() >= deadline { bail!("OpenCode device authorization expired; start the sign-in again"); }
        if sleep_cancellable(Duration::from_secs(interval), cancel).await { bail!("OpenCode sign-in cancelled"); }
        let (status, body) = post_json(http, &login.token_url(), &payload, "poll OpenCode Console device authorization").await?;
        let parsed: TokenResponse = serde_json::from_str(&body).unwrap_or_else(|_| TokenResponse { error: Some(body.clone()), ..Default::default() });
        if status.is_success() && let Some(access) = parsed.access_token.clone().filter(|s| !s.is_empty()) {
            return finish_login(&login.server, http, access, parsed).await;
        }
        match parsed.error.as_deref() {
            Some("authorization_pending") => continue,
            Some("slow_down") => interval = interval.saturating_add(5),
            Some(other) => bail!("Device authorization failed: {other}"),
            None => bail!("OpenCode device authorization failed (HTTP {}): {}", status.as_u16(), body.trim()),
        }
    }
}

async fn finish_login(server: &str, http: &reqwest::Client, access: String, token: TokenResponse) -> Result<OauthTokens> {
    #[derive(Deserialize, Default)]
    #[serde(default)]
    struct UserResponse { id: Option<String>, email: Option<String> }
    let user: UserResponse = http.get(format!("{}/api/user", server.trim_end_matches('/'))).bearer_auth(&access)
        .send().await.context("look up OpenCode Console account")?
        .error_for_status().context("OpenCode Console account lookup failed")?
        .json().await.context("parse OpenCode Console account")?;
    Ok(OauthTokens {
        access, refresh: token.refresh_token.unwrap_or_default(), expires_at: expires_at_ms(token.expires_in),
        server: server.into(), account_id: user.id, email: user.email,
    })
}

fn cancelled(cancel: Option<&AtomicBool>) -> bool { cancel.is_some_and(|c| c.load(Ordering::Relaxed)) }
async fn sleep_cancellable(mut remaining: Duration, cancel: Option<&AtomicBool>) -> bool {
    while remaining > Duration::ZERO {
        if cancelled(cancel) { return true; }
        let slice = remaining.min(Duration::from_millis(200));
        tokio::time::sleep(slice).await;
        remaining = remaining.saturating_sub(slice);
    }
    cancelled(cancel)
}
pub async fn run_device_login(server: Option<&str>, cancel: Option<&AtomicBool>, on_code: &(dyn Fn(&str, &str) + Sync)) -> Result<OauthTokens> {
    let login = start_device_login(server).await?;
    on_code(&login.verification_uri_complete, &login.user_code);
    poll_device_login(&login, cancel).await
}
pub fn open_browser(raw_url: &str) {
    let Ok(parsed) = url::Url::parse(raw_url.trim()) else { return; };
    let safe = parsed.scheme() == "https"
        || (parsed.scheme() == "http" && matches!(parsed.host_str(), Some("localhost" | "127.0.0.1" | "::1")));
    if safe { let _ = open::that_detached(parsed.as_str()); }
}
pub fn now_ms() -> u64 { crate::fs_util::now_unix_ms() }

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn auth_store_round_trip_and_api_key_lookup() -> Result<()> {
        let dir = tempdir()?;
        let path = dir.path().join("auth.json");
        let mut store = AuthStore::default();
        store.set_api_key("openrouter", "sk-or-123".into());
        store.save(&path)?;
        let loaded = AuthStore::load(&path)?;
        assert_eq!(loaded.api_key("openrouter").as_deref(), Some("sk-or-123"));
        assert!(loaded.api_key("opencode").is_none());
        Ok(())
    }

    #[test]
    fn oauth_store_round_trip_and_ignores_unknown_fields() -> Result<()> {
        let dir = tempdir()?;
        let path = dir.path().join("auth.json");
        std::fs::write(
            &path,
            r#"{"version":1,"providers":{"opencode":{"type":"oauth","access":"tok-1","refresh":"ref-1","expires_at":9999999999999,"email":"dev@example.com","extra_field":"ignored"}}}"#,
        )?;
        let loaded = AuthStore::load(&path)?;
        let tokens = loaded.oauth_tokens("opencode").unwrap();
        assert_eq!(tokens.access, "tok-1");
        assert_eq!(tokens.email.as_deref(), Some("dev@example.com"));
        Ok(())
    }
}
