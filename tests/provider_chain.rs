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
fn multi_auth_providers_and_profiles_switch_cleanly_without_auto_fallback() {
    use mochi::config::{ModelRole, format_model_ref, parse_model_ref};
    let mut s = UserSettings {
        provider: "opencode".into(),
        opencode_api_key: Some("oc-key-1234567890".into()),
        openrouter_api_key: Some("sk-or-v1-1234567890".into()),
        ..UserSettings::default()
    };
    // Both providers are authenticated simultaneously!
    assert_eq!(s.authenticated_providers(), vec!["opencode", "openrouter"]);
    assert!(format_provider_chain(&s).contains("OpenCode"));
    assert!(format_provider_chain(&s).contains("OpenRouter"));

    // Providers are distinct from Profiles: only "default" exists initially, not provider-named presets!
    assert_eq!(s.available_profiles().len(), 1);
    assert_eq!(s.available_profiles()[0].0, "default");
    s.ensure_default_profile();

    // Per-role `(provider, model)` routing can mix providers cleanly!
    s.set_model_for_role(ModelRole::Companion, format_model_ref("opencode", OPENCODE_COMPANION_MODEL));
    s.set_model_for_role(ModelRole::Executor, format_model_ref("openrouter", DEFAULT_EXECUTOR_MODEL));
    assert_eq!(parse_model_ref(&s.companion_model, s.active_provider()), ("opencode", OPENCODE_COMPANION_MODEL));
    assert_eq!(parse_model_ref(&s.executor_model, s.active_provider()), ("openrouter", DEFAULT_EXECUTOR_MODEL));

    // Create/save named Profile, rename it, switch between "default" and user profile, and delete!
    s.save_current_as_profile("hybrid").unwrap();
    assert_eq!(s.active_profile.as_deref(), Some("hybrid"));
    assert_eq!(s.rename_profile("hybrid", "mix").unwrap(), "mix");
    assert_eq!(s.active_profile.as_deref(), Some("mix"));
    assert_eq!(s.apply_profile("default").unwrap(), "default");
    assert_eq!(parse_model_ref(&s.companion_model, s.active_provider()).0, "openrouter");
    assert_eq!(s.apply_profile("mix").unwrap(), "mix");
    assert_eq!(parse_model_ref(&s.companion_model, s.active_provider()).0, "opencode");
    assert_eq!(parse_model_ref(&s.executor_model, s.active_provider()).0, "openrouter");
    assert_eq!(s.delete_profile("mix").unwrap(), "mix");
    assert_eq!(s.active_profile.as_deref(), Some("default"));
    // Deleting the last remaining profile fails closed cleanly!
    assert!(s.delete_profile("default").is_err());

    // OpenCode 1-method auth exclusivity: setting OAuth clears API key; setting API key clears OAuth!
    let tok = mochi::auth::OauthTokens {
        access: "acc".into(), refresh: "ref".into(), expires_at: 9_999_999_999_999,
        server: "https://opencode.ai/console".into(), account_id: None, email: Some("u@test".into()),
        org_id: None, org_name: None,
    };
    s.set_oauth_for("opencode", &tok);
    assert!(s.auth.oauth_tokens("opencode").is_some());
    assert!(s.auth.api_key("opencode").is_none());
    assert!(s.opencode_api_key.is_none());
    s.set_api_key_for("opencode", "oc-exclusive-key".into());
    assert!(s.auth.api_key("opencode").is_some());
    assert!(s.auth.oauth_tokens("opencode").is_none());

    // Clearing all credentials yields None (never fabricates a client!)
    s.clear_credential_for("openrouter");
    s.clear_credential_for("opencode");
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
async fn multi_provider_direct_router_routes_each_role_and_never_falls_back() -> Result<()> {
    let oc_mock = Arc::new(MockLlmClient::new([ResponseItem::assistant("ok from opencode")]));
    let or_mock = Arc::new(MockLlmClient::new([ResponseItem::assistant("ok from openrouter")]).with_decisions([(true, 0.92)]));
    let mut clients: std::collections::HashMap<String, Arc<dyn LlmClient>> = std::collections::HashMap::new();
    clients.insert("opencode".into(), Arc::clone(&oc_mock) as Arc<dyn LlmClient>);
    clients.insert("openrouter".into(), Arc::clone(&or_mock) as Arc<dyn LlmClient>);
    let router = ProviderChainClient::from_map("openrouter", clients);

    let input = [ResponseItem::user("hi")];
    // Explicit `opencode:` routes strictly to OpenCode with bare model slug!
    let r1 = router.respond(ResponseRequest::new(&format!("opencode:{OPENCODE_EXECUTOR_MODEL}"), &input)).await?;
    assert_eq!(r1.output_text(), "ok from opencode");
    assert_eq!(oc_mock.recorded_calls()[0].model, OPENCODE_EXECUTOR_MODEL);

    // Explicit `openrouter:` routes strictly to OpenRouter with bare model slug!
    let r2 = router.respond(ResponseRequest::new(&format!("openrouter:{DEFAULT_EXECUTOR_MODEL}"), &input)).await?;
    assert_eq!(r2.output_text(), "ok from openrouter");
    assert_eq!(or_mock.recorded_calls()[0].model, DEFAULT_EXECUTOR_MODEL);

    let dec = router.decide_noul(&format!("openrouter:{DEFAULT_DECIDER_MODEL}"), json!("state"), "ok?", "yes", "no", None).await?;
    assert_eq!(dec, Some((true, 0.92)));

    // Failure on OpenCode returns exact verbatim OpenCode error — ZERO silent fallback to OpenRouter!
    let mut mixed: std::collections::HashMap<String, Arc<dyn LlmClient>> = std::collections::HashMap::new();
    mixed.insert("opencode".into(), Arc::new(FailingClient("HTTP 429: Free usage limit reached")));
    mixed.insert("openrouter".into(), Arc::clone(&or_mock) as Arc<dyn LlmClient>);
    let no_fallback = ProviderChainClient::from_map("opencode", mixed);
    let err = no_fallback.respond(ResponseRequest::new(&format!("opencode:{OPENCODE_EXECUTOR_MODEL}"), &input)).await.unwrap_err().to_string();
    assert!(err.contains("OpenCode"));
    assert!(err.contains("HTTP 429: Free usage limit reached"));
    assert_eq!(or_mock.recorded_calls().len(), 1, "OpenRouter must NEVER be called as a silent fallback!");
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
fn setup_wizard_supports_opencode_keys_switching_and_signout() -> Result<()> {
    let _guard = OAUTH_ENV_LOCK.lock().unwrap();
    let dir = tempdir()?;
    let cfg_path = dir.path().join("config.json");
    let mut w = SetupWizardState::from_settings(&UserSettings::default(), cfg_path.clone(), dir.path().to_path_buf(), true);
    let mut chat = Vec::new();

    // Select OpenCode (row 0) -> Enter opens Configure menu -> EditKey saves cleanly & sets OpenCode defaults since first provider!
    w.provider_cursor = 0;
    handle_wizard_key(&mut w, &mut chat, KeyCode::Enter);
    assert_eq!(w.editing_provider, "opencode");
    let edit_idx = w.provider_actions().iter().position(|a| *a == mochi::setup_wizard::ProviderAction::EditKey).unwrap();
    w.action_cursor = edit_idx;
    handle_wizard_key(&mut w, &mut chat, KeyCode::Enter);
    assert!(w.is_editing_key());
    for c in "oc-live-key-987654321".chars() { handle_wizard_key(&mut w, &mut chat, KeyCode::Char(c)); }
    handle_wizard_key(&mut w, &mut chat, KeyCode::Enter);
    let saved = UserSettings::load_from(&cfg_path)?;
    assert_eq!(saved.auth.api_key("opencode").as_deref(), Some("oc-live-key-987654321"));
    assert_eq!(saved.opencode_api_key, None);
    assert_eq!(saved.companion_model, format!("opencode:{OPENCODE_COMPANION_MODEL}"));
    assert_eq!(saved.executor_model, format!("opencode:{OPENCODE_EXECUTOR_MODEL}"));
    assert_eq!(saved.decider_model, format!("opencode:{OPENCODE_DECIDER_MODEL}"));
    assert_eq!(saved.research_model, format!("opencode:{OPENCODE_RESEARCH_MODEL}"));

    // Re-open OpenCode Configure menu -> SignOut removes credential
    w.provider_cursor = 0;
    handle_wizard_key(&mut w, &mut chat, KeyCode::Enter);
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

    // Method 1: OpenCode Browser OAuth -> Enter starts, Esc cancels
    w.provider_cursor = 0;
    handle_wizard_key(&mut w, &mut chat, KeyCode::Enter);
    assert_eq!(w.editing_provider, "opencode");
    let oauth_idx = w.provider_actions().iter().position(|a| *a == mochi::setup_wizard::ProviderAction::OAuthLogin).unwrap();
    w.action_cursor = oauth_idx;
    assert_eq!(handle_wizard_key(&mut w, &mut chat, KeyCode::Enter), WizardAction::StartOAuthLogin);
    assert!(w.oauth_in_progress);
    let cancel_flag = w.oauth_cancel.clone().expect("cancel flag set");
    w.apply_oauth_code("https://opencode.ai/device", "ABCD-1234");
    assert!(w.oauth_prompt.as_deref().unwrap_or("").contains("ABCD-1234"));
    assert_eq!(handle_wizard_key(&mut w, &mut chat, KeyCode::Escape), WizardAction::None);
    assert!(cancel_flag.load(std::sync::atomic::Ordering::Relaxed));
    let _ = w.apply_oauth_done(Err("cancelled".into()));
    assert!(!w.oauth_in_progress);

    // Complete OAuth login -> persists to auth.json and activates OpenCode since no provider had credentials yet
    let tokens = mochi::auth::OauthTokens {
        access: "oauth-access-token".into(), refresh: "oauth-refresh-token".into(), expires_at: 9_999_999_999_999,
        server: "https://opencode.ai/console".into(), account_id: Some("acct-1".into()), email: Some("dev@example.com".into()),
        org_id: Some("org-1".into()), org_name: Some("Dev Org".into()),
    };
    let saved_oauth = w.apply_oauth_done(Ok(tokens))?;
    assert_eq!(saved_oauth.active_provider(), "opencode");
    assert!(ProviderChainClient::from_settings(&saved_oauth, None).is_some());
    assert!(saved_oauth.credential_for("opencode").expect("oauth cred").summary().contains("OAuth"));

    // Method 2: OpenCode API Key strictly replaces OpenCode OAuth (1-method exclusivity!)
    w.provider_cursor = 0;
    handle_wizard_key(&mut w, &mut chat, KeyCode::Enter);
    w.action_cursor = w.provider_actions().iter().position(|a| *a == mochi::setup_wizard::ProviderAction::EditKey).unwrap();
    handle_wizard_key(&mut w, &mut chat, KeyCode::Enter);
    for c in "oc-key-direct-12345".chars() { handle_wizard_key(&mut w, &mut chat, KeyCode::Char(c)); }
    handle_wizard_key(&mut w, &mut chat, KeyCode::Enter);
    let saved_oc_key = UserSettings::load_from(&cfg_path)?;
    assert_eq!(saved_oc_key.auth.api_key("opencode").as_deref(), Some("oc-key-direct-12345"));
    assert!(saved_oc_key.auth.oauth_tokens("opencode").is_none(), "Setting OpenCode API key must clear OpenCode OAuth!");

    // Method 3: OpenRouter API Key authenticated SIMULTANEOUSLY alongside OpenCode!
    w.provider_cursor = 1;
    handle_wizard_key(&mut w, &mut chat, KeyCode::Enter);
    assert_eq!(w.editing_provider, "openrouter");
    w.action_cursor = w.provider_actions().iter().position(|a| *a == mochi::setup_wizard::ProviderAction::EditKey).unwrap();
    handle_wizard_key(&mut w, &mut chat, KeyCode::Enter);
    for c in "sk-or-v1-third-method".chars() { handle_wizard_key(&mut w, &mut chat, KeyCode::Char(c)); }
    handle_wizard_key(&mut w, &mut chat, KeyCode::Enter);
    let saved_all = UserSettings::load_from(&cfg_path)?;
    assert_eq!(saved_all.auth.api_key("openrouter").as_deref(), Some("sk-or-v1-third-method"));
    assert_eq!(saved_all.auth.api_key("opencode").as_deref(), Some("oc-key-direct-12345"));
    assert_eq!(saved_all.authenticated_providers(), vec!["opencode", "openrouter"]);
    Ok(())
}

#[test]
fn setup_wizard_oauth_done_persists_oauth_and_activates_opencode() -> Result<()> {
    let _guard = OAUTH_ENV_LOCK.lock().unwrap();
    let dir = tempdir()?;
    let cfg_path = dir.path().join("config.json");
    let mut w = SetupWizardState::from_settings(&UserSettings::default(), cfg_path.clone(), dir.path().to_path_buf(), true);
    w.editing_provider = "opencode".into();
    let tokens = mochi::auth::OauthTokens {
        access: "access-token".into(), refresh: "refresh-token".into(), expires_at: 9_999_999_999_999,
        server: "https://opencode.ai/console".into(), account_id: Some("acct-1".into()), email: Some("dev@example.com".into()),
        org_id: Some("org-1".into()), org_name: Some("Dev Org".into()),
    };
    let saved = w.apply_oauth_done(Ok(tokens))?;
    assert_eq!(saved.active_provider(), "opencode");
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
fn tui_provider_error_card_surfaces_exact_error_and_switches_profile_or_model_or_stops() -> Result<()> {
    use mochi::config::{MochiConfig, ModelRole};
    use mochi::tui_state::{AppState, ChatFocus, PendingProviderError, RetryableAction, UiCommand, UiUpdate};
    use opentui::input::Modifiers;

    let dir = tempdir()?;
    let cfg_path = dir.path().join("config.json");
    let mut s = UserSettings::default();
    s.set_api_key_for("opencode", "oc-key-1111111111".into());
    s.set_api_key_for("openrouter", "sk-or-2222222222".into());
    s.create_profile("backup", Some(mochi::config::ModelProfile::openrouter_default())).unwrap();
    s.apply_provider_defaults("opencode");
    s.save_to(&cfg_path)?;

    let cfg = MochiConfig::for_workspace(dir.path());
    let mut app = AppState::from_config_with_data_dir(&cfg, &s, cfg_path.clone(), dir.path().to_path_buf());
    app.wizard.active = false;

    // 1) Receive exact role+model error -> opens ProviderError dock with verbatim message
    app.apply_update(UiUpdate::ProviderError(PendingProviderError {
        role: ModelRole::Companion,
        provider: "opencode".into(),
        model: OPENCODE_COMPANION_MODEL.into(),
        error: "OpenCode HTTP 429: Free usage limit reached".into(),
        retry_action: Some(RetryableAction::SendUserMessage("build cronnext".into())),
    }));
    assert_eq!(app.chat_focus, ChatFocus::ProviderError);
    assert!(app.pending_provider_error.as_ref().unwrap().error.contains("Free usage limit reached"));

    // 2) Pressing 'p' opens Profile Switcher pre-selecting alternate profile ("backup"); Enter switches & retries!
    assert!(app.handle_key(KeyCode::Char('p'), Modifiers::NONE).is_none());
    assert!(app.profile_modal_open);
    let cmd = app.handle_key(KeyCode::Enter, Modifiers::NONE);
    assert!(matches!(cmd, Some(UiCommand::SendUserMessage { ref text, .. }) if text == "build cronnext"));
    assert!(!app.profile_modal_open);
    assert_eq!(app.settings.active_profile.as_deref(), Some("backup"));
    assert_eq!(UserSettings::load_from(&cfg_path)?.active_profile.as_deref(), Some("backup"));

    // 3) Pressing 'm' opens the shared ModelPicker locked to the failing role only; Enter assigns & retries!
    app.apply_update(UiUpdate::ProviderError(PendingProviderError {
        role: ModelRole::Executor,
        provider: "openrouter".into(),
        model: DEFAULT_EXECUTOR_MODEL.into(),
        error: "OpenRouter HTTP 402: insufficient credits".into(),
        retry_action: Some(RetryableAction::SpecifierTurn { turn_summary: "retry spec".into() }),
    }));
    let _ = app.handle_key(KeyCode::Char('m'), Modifiers::NONE);
    assert!(app.quick_picker_open);
    assert_eq!(app.quick_picker.locked_role, Some(ModelRole::Executor));
    let retry_cmd = app.handle_key(KeyCode::Enter, Modifiers::NONE);
    assert!(matches!(retry_cmd, Some(UiCommand::RetrySpecifierTurn { .. })));
    assert!(!app.quick_picker_open);

    // 4) Pressing Esc on a model error stops cleanly without switching
    app.apply_update(UiUpdate::ProviderError(PendingProviderError {
        role: ModelRole::Companion,
        provider: "openrouter".into(),
        model: DEFAULT_EXECUTOR_MODEL.into(),
        error: "OpenRouter HTTP 503: upstream unavailable".into(),
        retry_action: Some(RetryableAction::SendUserMessage("build cronnext".into())),
    }));
    let stop_cmd = app.handle_key(KeyCode::Escape, Modifiers::NONE);
    assert!(stop_cmd.is_none());
    assert!(app.pending_provider_error.is_none());
    Ok(())
}
