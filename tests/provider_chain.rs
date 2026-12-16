use anyhow::{Result, anyhow};
use async_trait::async_trait;
use opentui::input::KeyCode;
use mochi::config::{
    DEFAULT_DECIDER_MODEL, DEFAULT_EXECUTOR_MODEL, DEFAULT_OPENCODE_DECISIONS_URL,
    DEFAULT_OPENCODE_MODELS_URL, DEFAULT_OPENCODE_URL, OPENCODE_DECIDER_MODEL,
    OPENCODE_EXECUTOR_MODEL, OPENCODE_COMPANION_MODEL, OPENCODE_RESEARCH_MODEL, UserSettings,
};
use mochi::llm::{DecisionChoice, LlmClient, MockLlmClient, ModelResponse, ProviderClient, ResponseItem, ResponseRequest};
use mochi::models_cache::load_or_fetch_catalog;
use mochi::provider_chain::{ProviderChainClient, format_provider_chain, map_model_for_provider};
use mochi::setup_wizard::{SetupWizardState, handle_wizard_key};
use serde_json::{Value, json};
use std::sync::Arc;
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
    async fn decide_batch(&self, _m: &str, _s: Value, _q: &[DecisionChoice<'_>], _sid: Option<&str>) -> Result<Option<std::collections::HashMap<String, f32>>> {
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

    // Setting OpenCode API key clears any legacy inline key in config.json.
    s.set_api_key_for("opencode", "oc-exclusive-key".into());
    assert_eq!(s.auth.api_key("opencode").as_deref(), Some("oc-exclusive-key"));
    assert!(s.opencode_api_key.is_none());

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

    let dec = router.decide_one(&format!("openrouter:{DEFAULT_DECIDER_MODEL}"), json!("state"), "ok?", "yes", "no", None).await?;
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
        "answers": { "verdict": { "type": "choice", "choice": "pass", "probabilities": { "pass": 0.91, "fail": 0.09 } } }
    }).to_string();
    let base2 = spawn_http_once(dec_body).await;
    let client = ProviderClient::with_endpoint("oc-key", format!("{base2}/api/v1/responses"));
    let dec = client.decide_one(OPENCODE_DECIDER_MODEL, json!("ctx"), "Approve?", "yes", "no", Some("mochi:p:c:probe_gate:x")).await?;
    assert_eq!(dec, Some((true, 0.91)));
    Ok(())
}

#[test]
fn setup_wizard_supports_opencode_and_openrouter_simultaneous_keys_and_signout() -> Result<()> {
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

    // OpenRouter API key authenticated simultaneously alongside OpenCode!
    w.provider_cursor = 1;
    handle_wizard_key(&mut w, &mut chat, KeyCode::Enter);
    assert_eq!(w.editing_provider, "openrouter");
    w.action_cursor = w.provider_actions().iter().position(|a| *a == mochi::setup_wizard::ProviderAction::EditKey).unwrap();
    handle_wizard_key(&mut w, &mut chat, KeyCode::Enter);
    for c in "sk-or-v1-simultaneous".chars() { handle_wizard_key(&mut w, &mut chat, KeyCode::Char(c)); }
    handle_wizard_key(&mut w, &mut chat, KeyCode::Enter);
    let saved_both = UserSettings::load_from(&cfg_path)?;
    assert_eq!(saved_both.authenticated_providers(), vec!["opencode", "openrouter"]);

    // Re-open OpenCode Configure menu -> SignOut removes credential while keeping OpenRouter intact
    w.provider_cursor = 0;
    handle_wizard_key(&mut w, &mut chat, KeyCode::Enter);
    let signout_idx = w.provider_actions().iter().position(|a| *a == mochi::setup_wizard::ProviderAction::SignOut).unwrap();
    w.action_cursor = signout_idx;
    handle_wizard_key(&mut w, &mut chat, KeyCode::Enter);
    assert!(!w.has_cred_for("opencode"));
    let after_unset = UserSettings::load_from(&cfg_path)?;
    assert_eq!(after_unset.auth.api_key("opencode"), None);
    assert_eq!(after_unset.auth.api_key("openrouter").as_deref(), Some("sk-or-v1-simultaneous"));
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
        retry_action: Some(RetryableAction::SendUserMessage("retry spec".into())),
    }));
    let _ = app.handle_key(KeyCode::Char('m'), Modifiers::NONE);
    assert!(app.quick_picker_open);
    assert_eq!(app.quick_picker.locked_role, Some(ModelRole::Executor));
    let retry_cmd = app.handle_key(KeyCode::Enter, Modifiers::NONE);
    assert!(matches!(retry_cmd, Some(UiCommand::SendUserMessage { .. })));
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

#[tokio::test]
async fn opencode_oauth_uses_responses_api_with_prompt_caching_and_no_spoof_headers() -> Result<()> {
    use mochi::auth::{OAuthSession, OauthTokens, ProviderCredential};
    use std::sync::Mutex;

    // 1) Verify should_send_cache_control: enabled for OpenCode OAuth, disabled for OpenCode API key
    let dir = tempdir()?;
    let auth_path = dir.path().join("auth.json");
    let tokens = OauthTokens {
        access: "tok-initial".into(),
        refresh: "ref-1".into(),
        expires_at: mochi::auth::now_ms() + 3_600_000,
        server: "http://127.0.0.1:1".into(),
        account_id: Some("acct-1".into()),
        email: Some("dev@example.com".into()),
    };
    let oauth_cred = ProviderCredential::OAuth(Arc::new(OAuthSession::new(tokens.clone(), auth_path.clone())));
    let oc_oauth = ProviderClient::with_credential(oauth_cred, DEFAULT_OPENCODE_URL);
    assert!(oc_oauth.should_send_cache_control("muse-ember-1.1", None));

    let oc_key = ProviderClient::with_endpoint("oc-key", DEFAULT_OPENCODE_URL);
    assert!(!oc_key.should_send_cache_control("muse-ember-1.1", None));

    // 2) Live local HTTP test: OAuth client hits /v1/responses, refreshes on 401, sends
    //    real per-session x-session-id + prompt_cache_key + cache_control, and sends ZERO
    //    x-opencode-client / x-opencode-org-id / hardcoded ses_ headers!
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let captured: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let cap_bg = Arc::clone(&captured);
    tokio::spawn(async move {
        for _ in 0..3 {
            let Ok((mut s, _)) = listener.accept().await else { break };
            let mut buf = vec![0u8; 16384];
            let n = s.read(&mut buf).await.unwrap_or(0);
            let raw = String::from_utf8_lossy(&buf[..n]).to_string();
            cap_bg.lock().unwrap().push(raw.clone());
            let first = raw.lines().next().unwrap_or("");
            let resp = if first.starts_with("POST /auth/device/token") {
                let b = r#"{"access_token":"tok-refreshed","refresh_token":"ref-2","expires_in":3600}"#;
                format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}", b.len())
            } else if raw.contains("Authorization: Bearer tok-initial") || raw.contains("authorization: Bearer tok-initial") {
                let b = r#"{"error":"expired"}"#;
                format!("HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}", b.len())
            } else {
                let b = r#"{"status":"completed","model":"muse-ember-1.1","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"cached ok"}]}],"usage":{"input_tokens":100,"input_tokens_details":{"cached_tokens":80},"output_tokens":5}}"#;
                format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}", b.len())
            };
            let _ = s.write_all(resp.as_bytes()).await;
        }
    });

    let mut tok2 = tokens;
    tok2.server = format!("http://{addr}");
    let cred2 = ProviderCredential::OAuth(Arc::new(OAuthSession::new(tok2, auth_path)));
    let client = ProviderClient::with_credential(cred2, format!("http://{addr}/v1/responses"))
        .with_provider_label("OpenCode");
    let items = [ResponseItem::user("hi")];
    let mut req = ResponseRequest::new("muse-ember-1.1", &items);
    req.session_id = Some("mochi:proj:conv:specifier");
    let out = client.respond(req).await?;
    assert_eq!(out.output_text(), "cached ok");
    assert_eq!(out.cached_tokens, 80);

    let reqs = captured.lock().unwrap();
    assert_eq!(reqs.len(), 3, "expected initial 401 -> token refresh -> retry 200");
    assert!(reqs[0].starts_with("POST /v1/responses "));
    assert!(reqs[1].starts_with("POST /auth/device/token "));
    assert!(reqs[2].starts_with("POST /v1/responses "));
    let final_lo = reqs[2].to_ascii_lowercase();
    assert!(final_lo.contains("authorization: bearer tok-refreshed"));
    assert!(final_lo.contains("x-session-id: mochi:proj:conv:specifier"));
    assert!(final_lo.contains("x-session-affinity: mochi:proj:conv:specifier"));
    assert!(reqs[2].contains("\"prompt_cache_key\":\"mochi:proj:conv:specifier\""));
    assert!(reqs[2].contains("\"cache_control\":{\"type\":\"ephemeral\"}"));
    assert!(!final_lo.contains("x-opencode-client"));
    assert!(!final_lo.contains("x-opencode-org-id"));
    assert!(!final_lo.contains("ses_d8cab860cffe"));
    assert!(!reqs[0].contains("/chat/completions"));
    Ok(())
}
