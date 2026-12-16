//! Provider credentials and OpenCode Console OAuth (`auth.json` beside `config.json`, `0600`).
//!
//! OpenCode's own CLI store (`~/.local/share/opencode/auth.json`) is deliberately not reused:
//! refresh tokens rotate on use, and sharing them would sign the other client out.

use crate::fs_util::{atomic_write_private, shared_http};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    collections::BTreeMap,
    fmt,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};
use tokio::sync::Mutex;

pub const DEFAULT_OPENCODE_AUTH_SERVER: &str = "https://opencode.ai/console";
pub const OPENCODE_OAUTH_ENV: &str = "MOCHI_DEV_OVERRIDE_ENABLE_OPENCODE_OAUTH";
const OPENCODE_OAUTH_CLIENT_ID: &str = "opencode-cli";
const DEVICE_GRANT: &str = "urn:ietf:params:oauth:grant-type:device_code";
const REFRESH_MARGIN_MS: u64 = 60_000;

/// OpenCode OAuth is gated behind an explicit developer env toggle.
pub fn opencode_oauth_enabled() -> bool {
    std::env::var(OPENCODE_OAUTH_ENV)
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

impl fmt::Debug for OauthTokens {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OauthTokens")
            .field("access", &"[redacted]")
            .field("refresh", &"[redacted]")
            .field("expires_at", &self.expires_at)
            .field("server", &self.server)
            .field("account_id", &self.account_id)
            .field("email", &self.email)
            .finish()
    }
}

impl fmt::Debug for StoredCredential {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ApiKey { .. } => f.write_str("ApiKey([redacted])"),
            Self::OAuth {
                expires_at, server, ..
            } => f
                .debug_struct("OAuth")
                .field("access", &"[redacted]")
                .field("refresh", &"[redacted]")
                .field("expires_at", expires_at)
                .field("server", server)
                .finish(),
        }
    }
}

impl fmt::Debug for AuthStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AuthStore")
            .field("providers", &self.providers.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl fmt::Debug for DeviceLogin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeviceLogin")
            .field("verification_uri_complete", &self.verification_uri_complete)
            .field("user_code", &self.user_code)
            .field("expires_in", &self.expires_in)
            .field("interval", &self.interval)
            .field("device_code", &"[redacted]")
            .field("server", &self.server)
            .finish()
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub struct OauthTokens {
    pub access: String,
    pub refresh: String,
    /// Unix epoch milliseconds.
    pub expires_at: u64,
    #[serde(default = "default_server")]
    pub server: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub account_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub email: Option<String>,
}

fn default_server() -> String {
    DEFAULT_OPENCODE_AUTH_SERVER.into()
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum StoredCredential {
    ApiKey {
        key: String,
    },
    #[serde(alias = "oauth")]
    OAuth {
        access: String,
        refresh: String,
        expires_at: u64,
        #[serde(default = "default_server")]
        server: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        account_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        email: Option<String>,
    },
}

impl From<&OauthTokens> for StoredCredential {
    fn from(t: &OauthTokens) -> Self {
        Self::OAuth {
            access: t.access.clone(),
            refresh: t.refresh.clone(),
            expires_at: t.expires_at,
            server: t.server.clone(),
            account_id: t.account_id.clone(),
            email: t.email.clone(),
        }
    }
}

impl StoredCredential {
    pub fn api_key(&self) -> Option<&str> {
        match self {
            Self::ApiKey { key } => Some(key.as_str()).filter(|k| !k.trim().is_empty()),
            Self::OAuth { .. } => None,
        }
    }

    pub fn oauth_tokens(&self) -> Option<OauthTokens> {
        match self {
            Self::OAuth {
                access,
                refresh,
                expires_at,
                server,
                account_id,
                email,
            } => Some(OauthTokens {
                access: access.clone(),
                refresh: refresh.clone(),
                expires_at: *expires_at,
                server: server.clone(),
                account_id: account_id.clone(),
                email: email.clone(),
            }),
            Self::ApiKey { .. } => None,
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub struct AuthStore {
    #[serde(default = "default_version")]
    pub version: u32,
    #[serde(default)]
    pub providers: BTreeMap<String, StoredCredential>,
}

fn default_version() -> u32 {
    1
}

impl Default for AuthStore {
    fn default() -> Self {
        Self {
            version: 1,
            providers: BTreeMap::new(),
        }
    }
}

impl AuthStore {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("read auth store {}", path.display()))?;
        serde_json::from_str(&raw).context("parse auth store JSON")
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let contents = serde_json::to_string_pretty(self)?;
        atomic_write_private(path, contents)
    }

    pub fn api_key(&self, provider: &str) -> Option<String> {
        self.providers
            .get(provider)
            .and_then(StoredCredential::api_key)
            .map(str::trim)
            .filter(|k| !k.is_empty())
            .map(str::to_string)
    }

    pub fn oauth_tokens(&self, provider: &str) -> Option<OauthTokens> {
        self.providers
            .get(provider)
            .and_then(StoredCredential::oauth_tokens)
    }

    pub fn set_api_key(&mut self, provider: &str, key: String) {
        self.providers
            .insert(provider.into(), StoredCredential::ApiKey { key });
        crate::system_log::emit(
            None,
            None,
            crate::system_log::SystemEventKind::AuthEvent {
                provider: provider.into(),
                action: "set_api_key".into(),
                ok: true,
                detail: "api_key_updated".into(),
            },
        );
    }

    pub fn set_oauth(&mut self, provider: &str, tokens: &OauthTokens) {
        self.providers
            .insert(provider.into(), StoredCredential::from(tokens));
        crate::system_log::emit(
            None,
            None,
            crate::system_log::SystemEventKind::AuthEvent {
                provider: provider.into(),
                action: "set_oauth".into(),
                ok: true,
                detail: "oauth_tokens_updated".into(),
            },
        );
    }

    pub fn remove(&mut self, provider: &str) -> Option<StoredCredential> {
        let removed = self.providers.remove(provider);
        crate::system_log::emit(
            None,
            None,
            crate::system_log::SystemEventKind::AuthEvent {
                provider: provider.into(),
                action: "logout".into(),
                ok: removed.is_some(),
                detail: if removed.is_some() { "removed" } else { "not_found" }.into(),
            },
        );
        removed
    }

    /// Build the runtime credential for request clients. OAuth is ignored unless gated on.
    pub fn runtime_credential(
        &self,
        provider: &str,
        store_path: impl AsRef<Path>,
    ) -> Option<ProviderCredential> {
        match self.providers.get(provider)? {
            StoredCredential::ApiKey { key } => {
                let key = key.trim();
                (!key.is_empty()).then(|| ProviderCredential::ApiKey(key.to_string()))
            }
            StoredCredential::OAuth { .. } => {
                if provider == "opencode" && opencode_oauth_enabled() {
                    self.oauth_tokens(provider).map(|tokens| {
                        ProviderCredential::OAuth(Arc::new(OAuthSession::new(
                            tokens,
                            store_path.as_ref().to_path_buf(),
                        )))
                    })
                } else {
                    None
                }
            }
        }
    }
}

#[derive(Clone)]
pub enum ProviderCredential {
    ApiKey(String),
    OAuth(Arc<OAuthSession>),
}

impl ProviderCredential {
    pub fn api_key(key: impl Into<String>) -> Self {
        Self::ApiKey(key.into())
    }

    pub fn is_oauth(&self) -> bool {
        matches!(self, Self::OAuth(_))
    }

    /// Human-readable, non-secret label for settings and diagnostics.
    pub fn summary(&self) -> String {
        match self {
            Self::ApiKey(key) => crate::config::mask_api_key(key),
            Self::OAuth(session) => match session.tokens.try_lock() {
                Ok(t) => match t.email.clone().filter(|s| !s.is_empty()) {
                    Some(label) => format!("OAuth ({label})"),
                    None => session.summary.clone(),
                },
                Err(_) => session.summary.clone(),
            },
        }
    }

    pub async fn bearer(&self) -> Result<String> {
        match self {
            Self::ApiKey(key) => Ok(key.clone()),
            Self::OAuth(session) => session.bearer(false).await,
        }
    }

    pub async fn force_refresh(&self) -> Result<String> {
        match self {
            Self::ApiKey(key) => Ok(key.clone()),
            Self::OAuth(session) => session.bearer(true).await,
        }
    }
}

pub struct OAuthSession {
    tokens: Mutex<OauthTokens>,
    store_path: PathBuf,
    http: reqwest::Client,
    summary: String,
}

impl OAuthSession {
    pub fn new(tokens: OauthTokens, store_path: PathBuf) -> Self {
        let summary = tokens
            .email
            .clone()
            .filter(|s| !s.is_empty())
            .map(|s| format!("OAuth ({s})"))
            .unwrap_or_else(|| "OAuth (OpenCode account)".into());
        Self {
            tokens: Mutex::new(tokens),
            store_path,
            http: shared_http().clone(),
            summary,
        }
    }

    async fn bearer(&self, force: bool) -> Result<String> {
        let mut tokens = self.tokens.lock().await;
        let now = now_ms();
        if force || tokens.expires_at <= now.saturating_add(REFRESH_MARGIN_MS) {
            self.refresh_locked(&mut tokens).await?;
        }
        Ok(tokens.access.clone())
    }

    async fn refresh_locked(&self, tokens: &mut OauthTokens) -> Result<()> {
        let url = format!("{}/auth/device/token", tokens.server.trim_end_matches('/'));
        let response = self
            .http
            .post(&url)
            .json(&json!({
                "grant_type": "refresh_token",
                "refresh_token": tokens.refresh,
                "client_id": OPENCODE_OAUTH_CLIENT_ID,
            }))
            .send()
            .await
            .context("refresh OpenCode Console token")?;
        let status = response.status();
        let body = response.text().await.unwrap_or_default();
        if status == reqwest::StatusCode::BAD_REQUEST && body.contains("invalid_grant") {
            bail!(
                "OpenCode Console session expired. Run `mochi auth login opencode --oauth` to sign in again."
            );
        }
        if !status.is_success() {
            bail!(
                "OpenCode Console token refresh failed (HTTP {}): {}",
                status.as_u16(),
                body.trim()
            );
        }
        let refreshed: TokenResponse =
            serde_json::from_str(&body).context("parse OpenCode token refresh response")?;
        let Some(access) = refreshed.access_token.filter(|s| !s.is_empty()) else {
            bail!("OpenCode Console token refresh returned no access token");
        };
        tokens.access = access;
        if let Some(refresh) = refreshed.refresh_token.filter(|s| !s.is_empty()) {
            tokens.refresh = refresh;
        }
        tokens.expires_at =
            now_ms().saturating_add(refreshed.expires_in.unwrap_or(3600).saturating_mul(1000));
        self.persist(tokens);
        Ok(())
    }

    fn persist(&self, tokens: &OauthTokens) {
        let result = (|| -> Result<()> {
            if let Some(parent) = self.store_path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            let lock_file = std::fs::OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .truncate(false)
                .open(self.store_path.with_extension("lock"))?;
            lock_file.lock()?;
            let res = (|| -> Result<()> {
                let mut store = AuthStore::load(&self.store_path)?;
                store.set_oauth("opencode", tokens);
                store.save(&self.store_path)
            })();
            let _ = lock_file.unlock();
            res
        })();
        if let Err(err) = result {
            eprintln!("warning: could not persist refreshed OpenCode credentials: {err}");
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
struct TokenResponse {
    #[serde(default)]
    access_token: Option<String>,
    #[serde(default)]
    refresh_token: Option<String>,
    #[serde(default)]
    expires_in: Option<u64>,
    #[serde(default)]
    error: Option<String>,
}

fn default_device_expires_in() -> u64 {
    900
}

fn default_device_interval() -> u64 {
    5
}

#[derive(Clone, Deserialize)]
pub struct DeviceLogin {
    #[serde(default)]
    pub verification_uri_complete: String,
    #[serde(default)]
    pub user_code: String,
    #[serde(default = "default_device_expires_in")]
    pub expires_in: u64,
    #[serde(default = "default_device_interval")]
    pub interval: u64,
    #[serde(default)]
    device_code: String,
    #[serde(skip)]
    server: String,
}

impl DeviceLogin {
    pub fn token_url(&self) -> String {
        format!("{}/auth/device/token", self.server.trim_end_matches('/'))
    }
}

/// Start the OpenCode Console device authorization flow.
pub async fn start_device_login(server: Option<&str>) -> Result<DeviceLogin> {
    let server = server
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_OPENCODE_AUTH_SERVER)
        .trim_end_matches('/')
        .to_string();
    if !server.starts_with("https://") && !server.starts_with("http://") {
        bail!("invalid OpenCode server URL '{server}' (expected an http(s):// URL)");
    }
    let http = shared_http();
    let response = http
        .post(format!("{server}/auth/device/code"))
        .json(&json!({ "client_id": OPENCODE_OAUTH_CLIENT_ID }))
        .send()
        .await
        .context("start OpenCode Console device authorization")?;
    let status = response.status();
    let body = response.text().await.unwrap_or_default();
    if !status.is_success() {
        bail!(
            "OpenCode Console device authorization failed (HTTP {}): {}",
            status.as_u16(),
            body.trim()
        );
    }
    let mut device: DeviceLogin =
        serde_json::from_str(&body).context("parse OpenCode device authorization response")?;
    if device.device_code.trim().is_empty()
        || device.user_code.trim().is_empty()
        || device.verification_uri_complete.trim().is_empty()
    {
        bail!("OpenCode Console returned an incomplete device authorization response");
    }
    let base = reqwest::Url::parse(&format!("{server}/"))
        .context("parse OpenCode auth server base URL")?;
    let resolved = base
        .join(device.verification_uri_complete.trim())
        .context("resolve OpenCode verification URL")?;
    if !matches!(resolved.scheme(), "http" | "https") {
        bail!("OpenCode Console returned a non-HTTP verification URL");
    }
    device.verification_uri_complete = resolved.to_string();
    device.server = server;
    Ok(device)
}

/// Wait for user approval of the device code, then fetch account identity and return tokens.
pub async fn poll_device_login(
    login: &DeviceLogin,
    cancel: Option<&AtomicBool>,
) -> Result<OauthTokens> {
    let http = shared_http();
    let mut interval = login.interval.max(1);
    let deadline = Instant::now() + Duration::from_secs(login.expires_in.max(1));
    loop {
        if cancelled(cancel) {
            bail!("OpenCode sign-in cancelled");
        }
        if Instant::now() >= deadline {
            bail!("OpenCode device authorization expired; start the sign-in again");
        }
        if sleep_cancellable(Duration::from_secs(interval), cancel).await {
            bail!("OpenCode sign-in cancelled");
        }
        let response = http
            .post(login.token_url())
            .json(&json!({
                "grant_type": DEVICE_GRANT,
                "device_code": login.device_code,
                "client_id": OPENCODE_OAUTH_CLIENT_ID,
            }))
            .send()
            .await
            .context("poll OpenCode Console device authorization")?;
        let status = response.status();
        let body = response.text().await.unwrap_or_default();
        let parsed: TokenResponse = serde_json::from_str(&body).unwrap_or(TokenResponse {
            access_token: None,
            refresh_token: None,
            expires_in: None,
            error: Some(body.clone()),
        });
        if status.is_success()
            && let Some(access) = parsed.access_token.clone().filter(|s| !s.is_empty())
        {
            return finish_login(&login.server, http, access, parsed).await;
        }
        match parsed.error.as_deref() {
            Some("authorization_pending") => continue,
            Some("slow_down") => {
                interval = interval.saturating_add(5);
                continue;
            }
            Some(other) => bail!("Device authorization failed: {other}"),
            None => bail!(
                "OpenCode device authorization failed (HTTP {}): {}",
                status.as_u16(),
                body.trim()
            ),
        }
    }
}

async fn finish_login(
    server: &str,
    http: &reqwest::Client,
    access: String,
    token: TokenResponse,
) -> Result<OauthTokens> {
    let base = server.trim_end_matches('/');
    let user: UserResponse = http
        .get(format!("{base}/api/user"))
        .bearer_auth(&access)
        .send()
        .await
        .context("look up OpenCode Console account")?
        .error_for_status()
        .context("OpenCode Console account lookup failed")?
        .json()
        .await
        .context("parse OpenCode Console account")?;
    Ok(OauthTokens {
        access,
        refresh: token.refresh_token.unwrap_or_default(),
        expires_at: now_ms().saturating_add(token.expires_in.unwrap_or(3600).saturating_mul(1000)),
        server: server.into(),
        account_id: user.id,
        email: user.email,
    })
}

#[derive(Debug, Clone, Deserialize)]
struct UserResponse {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    email: Option<String>,
}

fn cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.map(|c| c.load(Ordering::Relaxed)).unwrap_or(false)
}

async fn sleep_cancellable(duration: Duration, cancel: Option<&AtomicBool>) -> bool {
    let mut remaining = duration;
    while remaining > Duration::ZERO {
        if cancelled(cancel) {
            return true;
        }
        let slice = remaining.min(Duration::from_millis(200));
        tokio::time::sleep(slice).await;
        remaining = remaining.saturating_sub(slice);
    }
    cancelled(cancel)
}

pub async fn run_device_login(
    server: Option<&str>,
    cancel: Option<&AtomicBool>,
    on_code: &(dyn Fn(&str, &str) + Sync),
) -> Result<OauthTokens> {
    let login = start_device_login(server).await?;
    on_code(&login.verification_uri_complete, &login.user_code);
    poll_device_login(&login, cancel).await
}

pub fn open_browser(raw_url: &str) {
    let trimmed = raw_url.trim();
    let Ok(parsed) = url::Url::parse(trimmed) else {
        return;
    };
    let safe_scheme = match parsed.scheme() {
        "https" => true,
        "http" => matches!(parsed.host_str(), Some("localhost" | "127.0.0.1" | "::1")),
        _ => false,
    };
    if !safe_scheme {
        return;
    }
    let _ = open::that_detached(parsed.as_str());
}

pub fn now_ms() -> u64 {
    crate::fs_util::now_unix_ms()
}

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
    fn oauth_store_round_trip_and_ignores_legacy_org_fields() -> Result<()> {
        let dir = tempdir()?;
        let path = dir.path().join("auth.json");
        std::fs::write(
            &path,
            r#"{"version":1,"providers":{"opencode":{"type":"oauth","access":"tok-1","refresh":"ref-1","expires_at":9999999999999,"email":"dev@example.com","org_id":"legacy-org","org_name":"Legacy Lab"}}}"#,
        )?;
        let loaded = AuthStore::load(&path)?;
        let tokens = loaded.oauth_tokens("opencode").unwrap();
        assert_eq!(tokens.access, "tok-1");
        assert_eq!(tokens.email.as_deref(), Some("dev@example.com"));
        Ok(())
    }
}
