use anyhow::{Result, anyhow};
use async_trait::async_trait;
use opentui::input::KeyCode;
use mochi::config::{
    DEFAULT_DECIDER_MODEL, DEFAULT_EXECUTOR_MODEL, DEFAULT_OPENCODE_DECISIONS_URL,
    DEFAULT_OPENCODE_MODELS_URL, DEFAULT_OPENCODE_URL, OPENCODE_DECIDER_MODEL,
    OPENCODE_EXECUTOR_MODEL, OPENCODE_COMPANION_MODEL, OPENCODE_RESEARCH_MODEL, UserSettings,
};
use mochi::llm::{LlmClient, MockLlmClient, ModelResponse, ProviderClient, ResponseItem, ResponseRequest};
use mochi::models_cache::load_or_fetch_catalog;
use mochi::provider_chain::{ProviderChainClient, format_provider_chain, map_model_for_provider};
use mochi::setup_wizard::{SetupWizardState, WizardAction, handle_wizard_key};
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};

static OAUTH_ENV_LOCK: Mutex<()> = Mutex::new(());
use tempfile::tempdir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

async fn spawn_http_once(body: String) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        if let Ok((mut s, _)) = listener.accept().await {
            let mut buf = [0u8; 4096]; let _ = s.read(&mut buf).await;
            let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
            let _ = s.write_all(resp.as_bytes()).await;
        }
    });
    format!("http://{addr}")
}

struct FailingClient(&'static str);
#[async_trait]
impl LlmClient for FailingClient {
    async fn respond(&self, _req: ResponseRequest<'_>) -> Result<ModelResponse> { Err(anyhow!("{}", self.0)) }
    async fn decide_noul_batch(&self, _m: &str, _s: Value, _q: &[(&str, &str, &str, &str)], _sid: Option<&str>) -> Result<Option<std::collections::HashMap<String, f32>>> {
        Err(anyhow!("{}", self.0))
    }
}

#[test]
fn default_priority_prefers_opencode_and_respects_enable_disable() {
    let mut s = UserSettings {
        opencode_api_key: Some("oc-key-1234567890".into()),
        openrouter_api_key: Some("sk-or-v1-1234567890".into()),
        disabled_providers: vec![],
        ..UserSettings::default()
    };
    assert_eq!(s.normalized_priority(), vec!["opencode", "openrouter"]);
    let active: Vec<String> = s.active_providers().into_iter().map(|(p, _)| p).collect();
    assert_eq!(active, vec!["opencode", "openrouter"]);
    assert_eq!(s.effective_primary_provider(), "opencode");
    assert_eq!(s.responses_endpoint(), DEFAULT_OPENCODE_URL);
    assert_eq!(s.decisions_endpoint(), DEFAULT_OPENCODE_DECISIONS_URL);
    assert!(format_provider_chain(&s).contains("1. opencode [ON"));

    // Disabling opencode leaves openrouter active
    s.set_provider_enabled("opencode", false);
    assert_eq!(s.active_providers().into_iter().map(|(p, _)| p).collect::<Vec<_>>(), vec!["openrouter"]);
    assert_eq!(s.effective_primary_provider(), "openrouter");

    // Re-enabling and reversing priority puts openrouter first
    s.set_provider_enabled("opencode", true);
    s.provider_priority = vec!["openrouter".into(), "opencode".into()];
    assert_eq!(s.active_providers().into_iter().map(|(p, _)| p).collect::<Vec<_>>(), vec!["openrouter", "opencode"]);

    // Disabling all providers yields empty chain
    s.set_provider_enabled("openrouter", false);
    s.set_provider_enabled("opencode", false);
    assert!(ProviderChainClient::from_settings(&s, None).is_none());
}

#[test]
fn opencode_client_endpoints_and_model_mapping() {
    let oc = ProviderClient::with_endpoint("oc-test", DEFAULT_OPENCODE_URL);
    assert_eq!(oc.models_endpoint(), DEFAULT_OPENCODE_MODELS_URL);
    assert_eq!(oc.decisions_endpoint(), DEFAULT_OPENCODE_DECISIONS_URL);
    assert!(!oc.should_send_cache_control(OPENCODE_EXECUTOR_MODEL, None));

    assert_eq!(map_model_for_provider(OPENCODE_EXECUTOR_MODEL, "openrouter"), DEFAULT_EXECUTOR_MODEL);
    assert_eq!(map_model_for_provider(OPENCODE_DECIDER_MODEL, "openrouter"), DEFAULT_DECIDER_MODEL);
    assert_eq!(map_model_for_provider(DEFAULT_EXECUTOR_MODEL, "opencode"), OPENCODE_EXECUTOR_MODEL);
    assert_eq!(map_model_for_provider(DEFAULT_DECIDER_MODEL, "opencode"), OPENCODE_DECIDER_MODEL);
    assert_eq!(map_model_for_provider("custom/my-model", "openrouter"), "custom/my-model");
}

#[tokio::test]
async fn provider_chain_falls_back_with_mapped_models_and_reports_when_all_fail() -> Result<()> {
    let fallback_mock = Arc::new(MockLlmClient::new([ResponseItem::assistant("ok from openrouter")]).with_decisions([(true, 0.92)]));
    let chain = ProviderChainClient::from_clients(vec![
        ("opencode".into(), Arc::new(FailingClient("OpenCode HTTP 403 FreeTierError")) as Arc<dyn LlmClient>),
        ("openrouter".into(), Arc::clone(&fallback_mock) as Arc<dyn LlmClient>),
    ]);

    // Respond falls back from opencode -> openrouter and remaps muse-ember-1.1-free -> meta/muse-ember-1.1:free
    let input = [ResponseItem::user("hi")];
    let resp = chain.respond(ResponseRequest::new(OPENCODE_EXECUTOR_MODEL, &input)).await?;
    assert_eq!(resp.output_text(), "ok from openrouter");
    assert_eq!(fallback_mock.recorded_calls()[0].model, DEFAULT_EXECUTOR_MODEL);

    // Decision falls back from opencode (jev-1.13-free) -> openrouter (pplx-decider)
    let dec = chain.decide_noul(OPENCODE_DECIDER_MODEL, json!("state"), "ok?", "yes", "no", None).await?;
    assert_eq!(dec, Some((true, 0.92)));

    // When ALL configured providers fail, returns combined error naming every provider tried
    let dead_chain = ProviderChainClient::from_clients(vec![
        ("opencode".into(), Arc::new(FailingClient("403 blocked")) as Arc<dyn LlmClient>),
        ("openrouter".into(), Arc::new(FailingClient("429 quota exhausted")) as Arc<dyn LlmClient>),
    ]);
    let err = dead_chain.respond(ResponseRequest::new(OPENCODE_EXECUTOR_MODEL, &input)).await.unwrap_err().to_string();
    assert!(err.contains("All configured providers failed"));
    assert!(err.contains("opencode") && err.contains("403 blocked"));
    assert!(err.contains("openrouter") && err.contains("429 quota exhausted"));
    Ok(())
}

#[tokio::test]
async fn opencode_models_catalog_and_systemone_noul_parsing() -> Result<()> {
    let models_body = json!({
        "data": [
            {
                "id": OPENCODE_EXECUTOR_MODEL,
                "name": "Muse Ember 1.1 Free",
                "limit": { "context": 1048576 },
                "capabilities": { "tools": { "supported": true } },
                "cost": { "text": { "input": { "price": 0.1, "cache": { "read": 0.004, "write": 0.0 } } } }
            },
            {
                "id": "weird-null-model",
                "name": null,
                "limit": null,
                "capabilities": { "tools": false },
                "supported_parameters": null,
                "cost": { "text": { "input": { "price": null } } }
            }
        ]
    }).to_string();
    let base1 = spawn_http_once(models_body).await;
    let map = load_or_fetch_catalog(&reqwest::Client::new(), &format!("{base1}/inference/v1/models")).await;
    let caps = map.get(OPENCODE_EXECUTOR_MODEL).expect("parsed opencode model");
    assert_eq!(caps.context_length, 1_048_576);
    assert!(caps.supports_tools);
    assert!(caps.supports_cache_read);

    let dec_body = json!({
        "model": OPENCODE_DECIDER_MODEL,
        "answers": { "verdict": { "type": "noul", "noul": 0.91 } }
    }).to_string();
    let base2 = spawn_http_once(dec_body).await;
    let client = ProviderClient::with_endpoint("oc-key", format!("{base2}/api/v1/responses"));
    let dec = client.decide_noul(OPENCODE_DECIDER_MODEL, json!("ctx"), "Approve?", "yes", "no", Some("mochi:p:c:probe_gate:x")).await?;
    assert_eq!(dec, Some((true, 0.91)));
    Ok(())
}

#[test]
fn setup_wizard_supports_opencode_keys_priority_and_disable_toggle() -> Result<()> {
    let _guard = OAUTH_ENV_LOCK.lock().unwrap();
    let dir = tempdir()?;
    let cfg_path = dir.path().join("config.json");
    let mut w = SetupWizardState::from_settings(&UserSettings::default(), cfg_path.clone(), dir.path().to_path_buf(), true);
    let mut chat = Vec::new();

    // Select OpenCode (row 0 in priority order) -> Enter opens plain-English Configure menu!
    w.provider_cursor = 0;
    handle_wizard_key(&mut w, &mut chat, KeyCode::Enter);
    assert_eq!(w.provider, "opencode");
    assert_eq!(w.companion_model, OPENCODE_COMPANION_MODEL);
    assert_eq!(w.executor_model, OPENCODE_EXECUTOR_MODEL);
    assert_eq!(w.decider_model, OPENCODE_DECIDER_MODEL);
    assert_eq!(w.research_model, OPENCODE_RESEARCH_MODEL);

    // Choose EditKey action -> type key -> Enter saves cleanly
    let edit_idx = w.provider_actions().iter().position(|a| *a == mochi::setup_wizard::ProviderAction::EditKey).unwrap();
    w.action_cursor = edit_idx;
    handle_wizard_key(&mut w, &mut chat, KeyCode::Enter);
    assert!(w.is_editing_key());
    for c in "oc-live-key-987654321".chars() { handle_wizard_key(&mut w, &mut chat, KeyCode::Char(c)); }
    handle_wizard_key(&mut w, &mut chat, KeyCode::Enter);
    let saved = UserSettings::load_from(&cfg_path)?;
    assert_eq!(saved.auth.api_key("opencode").as_deref(), Some("oc-live-key-987654321"));
    assert_eq!(saved.opencode_api_key, None);
    assert!(saved.is_provider_enabled("opencode"));
    assert_eq!(saved.provider, "opencode");
    assert_eq!(saved.normalized_priority(), vec!["opencode", "openrouter"]);

    // Re-open OpenCode Configure menu -> test ToggleEnabled and SignOut actions (zero cryptic hotkeys!)
    w.provider_cursor = 0;
    handle_wizard_key(&mut w, &mut chat, KeyCode::Enter);
    let tog_idx = w.provider_actions().iter().position(|a| *a == mochi::setup_wizard::ProviderAction::ToggleEnabled).unwrap();
    w.action_cursor = tog_idx;
    handle_wizard_key(&mut w, &mut chat, KeyCode::Enter);
    assert!(!w.is_provider_enabled("opencode"));
    handle_wizard_key(&mut w, &mut chat, KeyCode::Enter);
    assert!(w.is_provider_enabled("opencode"));
    let signout_idx = w.provider_actions().iter().position(|a| *a == mochi::setup_wizard::ProviderAction::SignOut).unwrap();
    w.action_cursor = signout_idx;
    handle_wizard_key(&mut w, &mut chat, KeyCode::Enter);
    assert!(!w.has_cred_for("opencode"));
    let after_unset = UserSettings::load_from(&cfg_path)?;
    assert_eq!(after_unset.auth.api_key("opencode"), None);
    Ok(())
}

#[test]
fn setup_wizard_all_three_auth_methods_and_oauth_cancel() -> Result<()> {
    let _guard = OAUTH_ENV_LOCK.lock().unwrap();
    struct EnvRestore(Option<String>);
    impl Drop for EnvRestore {
        fn drop(&mut self) {
            unsafe {
                match &self.0 {
                    Some(v) => std::env::set_var(mochi::auth::OPENCODE_OAUTH_ENV, v),
                    None => std::env::remove_var(mochi::auth::OPENCODE_OAUTH_ENV),
                }
            }
        }
    }
    let _restore = EnvRestore(std::env::var(mochi::auth::OPENCODE_OAUTH_ENV).ok());
    unsafe { std::env::set_var(mochi::auth::OPENCODE_OAUTH_ENV, "1"); }

    let dir = tempdir()?;
    let cfg_path = dir.path().join("config.json");
    let mut w = SetupWizardState::from_settings(&UserSettings::default(), cfg_path.clone(), dir.path().to_path_buf(), true);
    let mut chat = Vec::new();

    // Method 1: OpenCode Browser OAuth (top action inside OpenCode Configure menu) -> Enter starts, Esc cancels
    w.provider_cursor = 0;
    handle_wizard_key(&mut w, &mut chat, KeyCode::Enter);
    assert_eq!(w.provider, "opencode");
    assert_eq!(w.provider_actions()[0], mochi::setup_wizard::ProviderAction::OAuthLogin);
    assert_eq!(handle_wizard_key(&mut w, &mut chat, KeyCode::Enter), WizardAction::StartOAuthLogin);
    assert!(w.oauth_in_progress);
    let cancel_flag = w.oauth_cancel.clone().expect("cancel flag set");
    w.apply_oauth_code("https://opencode.ai/device", "ABCD-1234");
    assert!(w.oauth_prompt.as_deref().unwrap_or("").contains("ABCD-1234"));
    assert_eq!(handle_wizard_key(&mut w, &mut chat, KeyCode::Escape), WizardAction::None);
    assert!(cancel_flag.load(std::sync::atomic::Ordering::Relaxed));
    let _ = w.apply_oauth_done(Err("cancelled".into()));
    assert!(!w.oauth_in_progress);

    // Complete OAuth login -> persists to auth.json and builds a live ProviderChainClient
    let tokens = mochi::auth::OauthTokens {
        access: "oauth-access-token".into(), refresh: "oauth-refresh-token".into(), expires_at: 9_999_999_999_999,
        server: "https://opencode.ai/console".into(), account_id: Some("acct-1".into()), email: Some("dev@example.com".into()),
        org_id: Some("org-1".into()), org_name: Some("Dev Org".into()),
    };
    let saved_oauth = w.apply_oauth_done(Ok(tokens))?;
    assert!(saved_oauth.is_provider_enabled("opencode"));
    assert!(ProviderChainClient::from_settings(&saved_oauth, None).is_some());
    assert!(saved_oauth.credential_for("opencode").expect("oauth cred").summary().contains("OAuth"));

    // Method 2: OpenCode API Key (drill into OpenCode -> EditKey)
    w.provider_cursor = 0;
    handle_wizard_key(&mut w, &mut chat, KeyCode::Enter);
    w.action_cursor = w.provider_actions().iter().position(|a| *a == mochi::setup_wizard::ProviderAction::EditKey).unwrap();
    handle_wizard_key(&mut w, &mut chat, KeyCode::Enter);
    for c in "oc-key-direct-12345".chars() { handle_wizard_key(&mut w, &mut chat, KeyCode::Char(c)); }
    handle_wizard_key(&mut w, &mut chat, KeyCode::Enter);
    let saved_oc_key = UserSettings::load_from(&cfg_path)?;
    assert_eq!(saved_oc_key.auth.api_key("opencode").as_deref(), Some("oc-key-direct-12345"));

    // Method 3: OpenRouter API Key + MakePrimary action
    w.provider_cursor = 1;
    handle_wizard_key(&mut w, &mut chat, KeyCode::Enter);
    assert_eq!(w.provider, "openrouter");
    w.action_cursor = w.provider_actions().iter().position(|a| *a == mochi::setup_wizard::ProviderAction::EditKey).unwrap();
    handle_wizard_key(&mut w, &mut chat, KeyCode::Enter);
    for c in "sk-or-v1-third-method".chars() { handle_wizard_key(&mut w, &mut chat, KeyCode::Char(c)); }
    handle_wizard_key(&mut w, &mut chat, KeyCode::Enter);
    let saved_all = UserSettings::load_from(&cfg_path)?;
    assert_eq!(saved_all.auth.api_key("openrouter").as_deref(), Some("sk-or-v1-third-method"));
    assert_eq!(saved_all.active_providers().len(), 2);

    // Direct list reordering via Shift+Up / Shift+Down (no nested MakePrimary menu item!)
    assert_eq!(w.provider_priority, vec!["opencode", "openrouter"]);
    w.provider_cursor = 1;
    mochi::setup_wizard::handle_wizard_key_mod(&mut w, &mut chat, KeyCode::Up, opentui::input::Modifiers::SHIFT);
    assert_eq!(w.provider_priority, vec!["openrouter", "opencode"]);
    assert_eq!(w.provider_cursor, 0);
    mochi::setup_wizard::handle_wizard_key_mod(&mut w, &mut chat, KeyCode::Down, opentui::input::Modifiers::SHIFT);
    assert_eq!(w.provider_priority, vec!["opencode", "openrouter"]);
    assert_eq!(w.provider_cursor, 1);
    Ok(())
}

#[test]
fn setup_wizard_oauth_done_persists_oauth_and_enables_opencode() -> Result<()> {
    let _guard = OAUTH_ENV_LOCK.lock().unwrap();
    let dir = tempdir()?;
    let cfg_path = dir.path().join("config.json");
    let mut w = SetupWizardState::from_settings(&UserSettings::default(), cfg_path.clone(), dir.path().to_path_buf(), true);
    w.provider = "opencode".into();
    let tokens = mochi::auth::OauthTokens {
        access: "access-token".into(), refresh: "refresh-token".into(), expires_at: 9_999_999_999_999,
        server: "https://opencode.ai/console".into(), account_id: Some("acct-1".into()), email: Some("dev@example.com".into()),
        org_id: Some("org-1".into()), org_name: Some("Dev Org".into()),
    };
    let saved = w.apply_oauth_done(Ok(tokens))?;
    assert!(saved.is_provider_enabled("opencode"));
    let loaded = UserSettings::load_from(&cfg_path)?;
    let stored = loaded.auth.oauth_tokens("opencode").expect("oauth tokens persisted to auth.json");
    assert_eq!(stored.email.as_deref(), Some("dev@example.com"));
    assert_eq!(loaded.opencode_api_key, None);
    Ok(())
}

#[tokio::test]
async fn opencode_device_login_end_to_end_deserializes_device_code_and_resolves_relative_url() -> Result<()> {
    use std::sync::{Arc, Mutex, atomic::{AtomicUsize, Ordering}};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let token_polls = Arc::new(AtomicUsize::new(0));
    let polls_srv = Arc::clone(&token_polls);

    let srv = tokio::spawn(async move {
        for _ in 0..5 {
            let Ok((mut sock, _)) = listener.accept().await else { break; };
            let mut buf = [0u8; 4096];
            let n = sock.read(&mut buf).await.unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]);
            let first = req.lines().next().unwrap_or("");
            let (status, body) = if first.starts_with("POST /auth/device/code ") {
                ("200 OK", r#"{"device_code":"dev-secret-123","user_code":"WXYZ-9999","verification_uri_complete":"/auth/device?user_code=WXYZ-9999","expires_in":120,"interval":1}"#.to_string())
            } else if first.starts_with("POST /auth/device/token ") {
                assert!(req.contains("dev-secret-123"), "token poll must include deserialized device_code");
                let count = polls_srv.fetch_add(1, Ordering::SeqCst);
                if count == 0 {
                    ("400 Bad Request", r#"{"error":"authorization_pending"}"#.to_string())
                } else {
                    ("200 OK", r#"{"access_token":"tok-acc","refresh_token":"tok-ref","expires_in":3600,"org_id":"org-42"}"#.to_string())
                }
            } else if first.starts_with("GET /api/user ") {
                ("200 OK", r#"{"id":"usr-1","email":"dev@mochi.dev"}"#.to_string())
            } else if first.starts_with("GET /api/orgs ") {
                ("200 OK", r#"[{"id":"org-42","name":"Mochi Lab"}]"#.to_string())
            } else {
                ("404 Not Found", r#"{"error":"not_found"}"#.to_string())
            };
            let resp = format!("HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
            let _ = sock.write_all(resp.as_bytes()).await;
        }
    });

    let seen_code: Arc<Mutex<Option<(String, String)>>> = Arc::new(Mutex::new(None));
    let seen_cb = Arc::clone(&seen_code);
    let server_url = format!("http://{addr}");
    let tokens = mochi::auth::run_device_login(Some(&server_url), None, &move |url, code| {
        *seen_cb.lock().unwrap() = Some((url.to_string(), code.to_string()));
    }).await?;
    let _ = srv.await;

    let (seen_url, seen_user_code) = seen_code.lock().unwrap().clone().expect("on_code invoked");
    assert_eq!(seen_url, format!("http://{addr}/auth/device?user_code=WXYZ-9999"));
    assert_eq!(seen_user_code, "WXYZ-9999");
    assert_eq!(token_polls.load(Ordering::SeqCst), 2);
    assert_eq!(tokens.access, "tok-acc");
    assert_eq!(tokens.refresh, "tok-ref");
    assert_eq!(tokens.email.as_deref(), Some("dev@mochi.dev"));
    assert_eq!(tokens.org_id.as_deref(), Some("org-42"));
    assert_eq!(tokens.org_name.as_deref(), Some("Mochi Lab"));
    Ok(())
}

#[test]
fn sandbox_detect_outside_paths_handles_spaces_in_quoted_and_escaped_paths() -> Result<()> {
    let dir = tempdir()?;
    let ws = dir.path().join("workspace");
    let data = dir.path().join("Application Support/mochi/projects/proj1");
    let conv = data.join("conversations/conv-1");
    let probes = conv.join("probes");
    std::fs::create_dir_all(&ws)?;
    std::fs::create_dir_all(&probes)?;

    let mut cfg = mochi::config::MochiConfig::for_workspace(&ws);
    cfg.project_data_dir = data.clone();
    cfg.conversation_dir = conv.clone();
    let policy = mochi::sandbox::SandboxPolicy::from_config(&cfg);

    let probe_file = probes.join("cronnext.rs");
    let p_str = probe_file.display().to_string();
    let escaped = p_str.replace(' ', r"\ ");

    // Quoted (double & single) and backslash-escaped allowed paths with spaces must NOT trigger denial.
    assert!(mochi::sandbox::detect_outside_paths(&format!(r#"cat "{p_str}""#), &ws, &policy).is_empty());
    assert!(mochi::sandbox::detect_outside_paths(&format!("ls -la '{p_str}'"), &ws, &policy).is_empty());
    assert!(mochi::sandbox::detect_outside_paths(&format!("cat <<'EOF' > \"{p_str}\"\nfn main() {{}}\nEOF"), &ws, &policy).is_empty());
    assert!(mochi::sandbox::detect_outside_paths(&format!("cat {escaped}"), &ws, &policy).is_empty());

    // Outside paths containing spaces MUST still be caught and reported intact.
    let outside = mochi::sandbox::detect_outside_paths(r#"cat "/Users/alice/My Secret Folder/key.txt""#, &ws, &policy);
    assert_eq!(outside.len(), 1);
    assert!(outside[0].display().to_string().ends_with("My Secret Folder/key.txt"));
    Ok(())
}

#[tokio::test]
async fn provider_chain_cools_down_hard_quota_429_without_retry_storm() -> Result<()> {
    use std::sync::{Arc, atomic::{AtomicUsize, Ordering}};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    // Server 1: returns hard-quota 429 refusal with Retry-After: 20 (must fail fast on attempt 1 + enter cooldown)
    let l1 = TcpListener::bind("127.0.0.1:0").await?;
    let a1 = l1.local_addr()?;
    let hits1 = Arc::new(AtomicUsize::new(0));
    let h1 = Arc::clone(&hits1);
    let s1 = tokio::spawn(async move {
        while let Ok((mut sock, _)) = l1.accept().await {
            let mut buf = [0u8; 4096];
            let n = sock.read(&mut buf).await.unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]);
            let (status, body) = if req.starts_with("POST ") {
                h1.fetch_add(1, Ordering::SeqCst);
                ("429 Too Many Requests", r#"{"error":{"message":"Free usage limit reached. Subscribe to keep going."}}"#)
            } else {
                ("200 OK", r#"{"data":[]}"#)
            };
            let resp = format!("HTTP/1.1 {status}\r\nRetry-After: 20\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
            let _ = sock.write_all(resp.as_bytes()).await;
        }
    });

    // Server 2: healthy fallback returns 200 OK
    let l2 = TcpListener::bind("127.0.0.1:0").await?;
    let a2 = l2.local_addr()?;
    let hits2 = Arc::new(AtomicUsize::new(0));
    let h2 = Arc::clone(&hits2);
    let s2 = tokio::spawn(async move {
        while let Ok((mut sock, _)) = l2.accept().await {
            let mut buf = [0u8; 4096];
            let n = sock.read(&mut buf).await.unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]);
            let body = if req.starts_with("POST ") {
                h2.fetch_add(1, Ordering::SeqCst);
                r#"{"id":"r1","model":"fallback-m","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"OK"}]}],"usage":{"input_tokens":5,"output_tokens":2}}"#
            } else {
                r#"{"data":[]}"#
            };
            let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
            let _ = sock.write_all(resp.as_bytes()).await;
        }
    });

    let chain = ProviderChainClient::from_clients(vec![
        ("opencode".into(), Arc::new(ProviderClient::with_endpoint("k1", format!("http://{a1}/responses"))) as Arc<dyn LlmClient>),
        ("openrouter".into(), Arc::new(ProviderClient::with_endpoint("k2", format!("http://{a2}/responses"))) as Arc<dyn LlmClient>),
    ]);

    let t0 = std::time::Instant::now();
    let r1 = chain.respond(ResponseRequest::new("test-m", &[ResponseItem::user("hi")])).await?;
    let r2 = chain.respond(ResponseRequest::new("test-m", &[ResponseItem::user("hi2")])).await?;
    assert!(t0.elapsed().as_secs() < 5, "hard-quota 429 must fail fast without sleeping Retry-After");
    assert_eq!(r1.output_text(), "OK");
    assert_eq!(r2.output_text(), "OK");
    assert_eq!(hits1.load(Ordering::SeqCst), 1, "provider 1 should be hit once then skipped during cooldown");
    assert_eq!(hits2.load(Ordering::SeqCst), 2, "fallback provider should serve both calls");
    s1.abort();
    s2.abort();
    Ok(())
}
