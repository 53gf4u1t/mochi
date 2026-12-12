use anyhow::{Result, anyhow};
use async_trait::async_trait;
use opentui::input::KeyCode;
use mochi::config::{
    DEFAULT_DECIDER_MODEL, DEFAULT_EXECUTOR_MODEL, DEFAULT_OPENCODE_DECISIONS_URL,
    DEFAULT_OPENCODE_MODELS_URL, DEFAULT_OPENCODE_URL, OPENCODE_DECIDER_MODEL,
    OPENCODE_EXECUTOR_MODEL, OPENCODE_ORCHESTRATOR_MODEL, OPENCODE_RESEARCH_MODEL, UserSettings,
};
use mochi::llm::{LlmClient, MockLlmClient, ModelResponse, ProviderClient, ResponseItem, ResponseRequest};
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
        "data": [{
            "id": OPENCODE_EXECUTOR_MODEL,
            "limit": { "context": 1048576 },
            "capabilities": { "tools": { "supported": true } },
            "cost": { "text": { "input": { "price": 0.1, "cache": { "read": 0.004, "write": 0.0 } } } }
        }]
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
    let dir = tempdir()?;
    let cfg_path = dir.path().join("config.json");
    let mut w = SetupWizardState::from_settings(&UserSettings::default(), cfg_path.clone(), dir.path().to_path_buf(), true);
    let mut chat = Vec::new();

    // Switch to OpenCode via Tab -> defaults load jev-1.13-free, nemotron, muse-ember-1.1-free
    handle_wizard_key(&mut w, &mut chat, KeyCode::Tab);
    assert_eq!(w.provider, "opencode");
    assert_eq!(w.orchestrator_model, OPENCODE_ORCHESTRATOR_MODEL);
    assert_eq!(w.executor_model, OPENCODE_EXECUTOR_MODEL);
    assert_eq!(w.decider_model, OPENCODE_DECIDER_MODEL);
    assert_eq!(w.research_model, OPENCODE_RESEARCH_MODEL);

    // Type OpenCode key + Enter -> saved cleanly
    for c in "oc-live-key-987654321".chars() { handle_wizard_key(&mut w, &mut chat, KeyCode::Char(c)); }
    handle_wizard_key(&mut w, &mut chat, KeyCode::Enter);
    let saved = UserSettings::load_from(&cfg_path)?;
    assert_eq!(saved.auth.api_key("opencode").as_deref(), Some("oc-live-key-987654321"));
    assert_eq!(saved.opencode_api_key, None);
    assert!(saved.is_provider_enabled("opencode"));
    assert_eq!(saved.provider, "opencode");
    assert_eq!(saved.normalized_priority(), vec!["opencode", "openrouter"]);
    Ok(())
}
