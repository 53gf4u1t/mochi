use anyhow::Result;
use mochi::llm::{LlmClient, MockLlmClient, ResponseItem};
use mochi::web_fetch::{WebFetcher, extract_readable_markdown, validate_safe_url};
use mochi::web_research::{WebResearchManager, WebToolkit};
use mochi::web_search::{BoundedLru, RustXngClient, VALID_CATEGORIES, normalize_category, strip_tracking_params};
use std::sync::{Arc, atomic::{AtomicUsize, Ordering}};
use std::time::Duration;
use tempfile::tempdir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

async fn spawn_http_mock(
    handler: impl Fn(&str) -> (String, String) + Send + Sync + 'static,
) -> (String, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_bg = Arc::clone(&hits);
    let handler = Arc::new(handler);
    tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else { break; };
            let h = Arc::clone(&handler);
            let c = Arc::clone(&hits_bg);
            tokio::spawn(async move {
                let mut buf = [0u8; 4096];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let path = req.lines().next().and_then(|l| l.split_whitespace().nth(1)).unwrap_or("/");
                c.fetch_add(1, Ordering::SeqCst);
                let (ct, body) = h(path);
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            });
        }
    });
    (format!("http://{addr}"), hits)
}

#[tokio::test]
async fn rustxng_categories_dedupe_tracking_strip_and_lru_cache() -> Result<()> {
    for cat in VALID_CATEGORIES {
        assert_eq!(normalize_category(Some(cat))?, cat);
    }
    assert!(normalize_category(Some("bogus-category")).is_err());
    assert_eq!(
        strip_tracking_params("https://example.com/docs?utm_source=x&fbclid=1&page=2"),
        "https://example.com/docs?page=2"
    );

    let (base, hits) = spawn_http_mock(|path| {
        assert!(path.starts_with("/search?"), "unexpected path: {path}");
        (
            "application/json".into(),
            serde_json::json!({
                "results": [
                    { "title": "Ghostty Config", "url": "https://ghostty.org/docs/config?utm_source=test", "content": "Key = value config file", "engines": ["duckduckgo"] },
                    { "title": "Ghostty Config Duplicate", "url": "https://ghostty.org/docs/config?fbclid=999", "content": "Dup entry", "engines": ["bing"] },
                    { "title": "RustXNG Repo", "url": "https://github.com/kuboes/RustXNG", "content": "Fast Rust metasearch", "engines": ["github"] }
                ]
            }).to_string(),
        )
    }).await;

    let tmp = tempdir()?;
    let client = RustXngClient::new(tmp.path().to_path_buf(), 18999, Some(base));
    let r1 = client.search("ghostty config", Some("it"), 6).await?;
    assert!(!r1.cached);
    assert_eq!(r1.hits.len(), 2, "tracking-param duplicate URL must be deduped");
    assert_eq!(r1.hits[0].url, "https://ghostty.org/docs/config");
    assert_eq!(hits.load(Ordering::SeqCst), 1);

    // Second identical query must return from in-memory LRU cache (0 extra HTTP calls!)
    let r2 = client.search("ghostty config", Some("it"), 6).await?;
    assert!(r2.cached);
    assert_eq!(hits.load(Ordering::SeqCst), 1);

    // Bounded LRU eviction
    let mut lru = BoundedLru::new(2, Duration::from_secs(60));
    lru.put("a", 1);
    lru.put("b", 2);
    lru.put("c", 3);
    assert_eq!(lru.len(), 2);
    assert_eq!(lru.get(&"a"), None);
    assert_eq!(lru.get(&"c"), Some(3));
    Ok(())
}

#[tokio::test]
async fn web_fetch_ssrf_guard_readability_markdown_and_truncation() -> Result<()> {
    // SSRF guard must reject loopback and link-local metadata IPs by default
    assert!(validate_safe_url("http://127.0.0.1:8080/secret", false).await.is_err());
    assert!(validate_safe_url("http://169.254.169.254/latest/meta-data", false).await.is_err());
    assert!(validate_safe_url("file:///etc/passwd", false).await.is_err());

    let (base, hits) = spawn_http_mock(|path| {
        if path == "/huge" {
            return ("text/plain".into(), "A".repeat(2_000_000));
        }
        let html = format!(
            "<html><head><title>Ghostty Docs</title></head><body>\
             <nav>Home | Pricing | Login</nav><script>alert(1)</script>\
             <article><h1>Ghostty Config</h1><p>Ghostty uses a plain key = value config file on macOS.</p>\
             <p>{}</p></article></body></html>",
            "Detailed documentation paragraph. ".repeat(200)
        );
        ("text/html; charset=utf-8".into(), html)
    }).await;

    let (title, md) = extract_readable_markdown(
        "<html><head><title>T</title></head><body><nav>NAV</nav><article><h1>Hi</h1><p>Main article body with enough words to pass readability heuristics cleanly.</p></article></body></html>",
        "https://example.com/a",
    );
    assert_eq!(title, "T");
    assert!(md.contains("Main article body"));

    let fetcher = WebFetcher::new(2_000, true);
    let page = fetcher.fetch(&format!("{base}/docs")).await?;
    assert!(page.title.contains("Ghostty"));
    assert!(page.markdown.contains("key = value"));
    assert!(page.truncated);
    assert!(page.markdown.chars().count() <= 2_100);
    assert_eq!(hits.load(Ordering::SeqCst), 1);

    // Cached fetch should not hit server again
    let page2 = fetcher.fetch(&format!("{base}/docs")).await?;
    assert!(page2.cached);
    assert_eq!(hits.load(Ordering::SeqCst), 1);

    // Streaming 1.5 MB cap must stop reading cleanly and truncate output without OOM
    let huge = fetcher.fetch(&format!("{base}/huge")).await?;
    assert!(huge.truncated, "oversized page must be marked truncated");
    assert!(huge.markdown.chars().count() <= 2_100);
    Ok(())
}

#[tokio::test]
async fn web_research_manager_spawn_push_delivery_send_and_kill() -> Result<()> {
    let (base, _) = spawn_http_mock(|_| {
        (
            "application/json".into(),
            serde_json::json!({
                "results": [
                    { "title": "Rust 2024", "url": "https://doc.rust-lang.org/edition-guide", "content": "Edition 2024 stabilized let-chains.", "engines": ["ddg"] }
                ]
            }).to_string(),
        )
    }).await;

    let tmp = tempdir()?;
    let llm: Arc<dyn LlmClient> = Arc::new(MockLlmClient::new([
        ResponseItem::function_call("s1", "web_search", r#"{"query":"rust 2024","category":"it","limit":4}"#),
        ResponseItem::assistant("- Rust 2024 stabilized let-chains (https://doc.rust-lang.org/edition-guide)."),
        ResponseItem::assistant("Follow-up confirmed: edition = \"2024\" in Cargo.toml."),
    ]));
    let toolkit = WebToolkit::new(tmp.path().to_path_buf(), 18998, Some(base));
    let mut mgr = WebResearchManager::new(llm, "nvidia/nemotron-3.5-lightning:free".into(), toolkit, Some(tmp.path().join("research")));

    let rid = mgr.spawn("Search rust 2024 edition highlights", "Bullet list with URLs")?;
    let note = mgr.wait_for_next().await.expect("completion pushed automatically");
    assert_eq!(note.research_id, rid);
    assert!(note.ok);
    assert!(note.report.contains("let-chains"));
    assert!(tmp.path().join("research").join(format!("{rid}.jsonl")).is_file());

    // Continue existing thread via send()
    let ack = mgr.send(&rid, "Also confirm Cargo.toml edition syntax")?;
    assert!(ack.contains(&rid), "unexpected ack: {ack}");
    let note2 = mgr.wait_for_next().await.expect("follow-up completion pushed");
    assert!(note2.report.contains("2024"));

    // Kill works cleanly
    let kill_msg = mgr.kill(&rid);
    assert!(kill_msg.contains("Removed") || kill_msg.contains("Killed"));
    Ok(())
}

#[tokio::test]
async fn exa_lite_default_fresh_auto_upgrade_and_cost_guards() -> Result<()> {
    use mochi::exa::rustxng_exa_overlay;
    // Overlay enables exaapi lite (results_per_page=8, highlights=500, weight=2.0) with zero plaintext key
    let toml = rustxng_exa_overlay(true);
    assert!(toml.contains("search_type = \"lite\"") && toml.contains("results_per_page = 8") && !toml.contains("api_key"));

    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let captured = Arc::new(std::sync::Mutex::new(Vec::<serde_json::Value>::new()));
    let cap_bg = Arc::clone(&captured);
    tokio::spawn(async move {
        for _ in 0..2 {
            let Ok((mut sock, _)) = listener.accept().await else { break; };
            let mut buf = [0u8; 8192];
            let n = sock.read(&mut buf).await.unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]);
            if let Some(body_s) = req.split("\r\n\r\n").nth(1)
                && let Ok(v) = serde_json::from_str::<serde_json::Value>(body_s)
            { cap_bg.lock().unwrap().push(v); }
            let body = serde_json::json!({"results":[{"url":"https://exa.ai/docs","title":"Exa Docs","highlights":["Fast neural search."]}]}).to_string();
            let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
            let _ = sock.write_all(resp.as_bytes()).await;
        }
    });

    let tmp = tempdir()?;
    let client = RustXngClient::new(tmp.path().to_path_buf(), 18997, None)
        .with_exa(Some("exa-test-key".into()), Some(format!("http://{addr}/search")));
    // 1. Exa-exclusive category with fresh=false -> stays on cheap `lite`, caps numResults <= 10, no maxAgeHours
    let r1 = client.search_with_options("attention paper", Some("research paper"), 25, false).await?;
    assert_eq!(r1.hits[0].engine, "exa:lite");
    // 2. fresh=true -> upgrades to `auto` + `maxAgeHours=0` live crawl
    let r2 = client.search_with_options("breaking rust release", Some("news"), 8, true).await?;
    assert_eq!(r2.hits[0].engine, "exa:auto");

    let reqs = captured.lock().unwrap().clone();
    assert_eq!(reqs.len(), 2);
    assert_eq!(reqs[0]["type"], "lite");
    assert_eq!(reqs[0]["numResults"], 10); // cost guard: never > 10!
    assert_eq!(reqs[0]["category"], "research paper");
    assert!(reqs[0]["contents"].get("maxAgeHours").is_none());
    assert_eq!(reqs[1]["type"], "auto");
    assert_eq!(reqs[1]["contents"]["maxAgeHours"], 0);
    Ok(())
}

#[tokio::test]
async fn http_retry_recovers_after_transient_503_and_formats_friendly_ui_error() -> Result<()> {
    use mochi::http_retry::{UiError, send_with_retries};
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let attempts = Arc::new(AtomicUsize::new(0));
    let att_bg = Arc::clone(&attempts);
    tokio::spawn(async move {
        for _ in 0..10 {
            let Ok((mut sock, _)) = listener.accept().await else { break; };
            let n = att_bg.fetch_add(1, Ordering::SeqCst);
            let mut buf = [0u8; 2048];
            let _ = sock.read(&mut buf).await;
            let resp = if n < 2 {
                "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 18\r\nConnection: close\r\n\r\n{\"message\":\"busy\"}"
            } else if n == 2 {
                "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok"
            } else {
                "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 18\r\nConnection: close\r\n\r\n{\"message\":\"down\"}"
            };
            let _ = sock.write_all(resp.as_bytes()).await;
        }
    });

    let client = reqwest::Client::new();
    let url = format!("http://{addr}/test");
    // Recovers cleanly on attempt #3 after 2 transient 503s (using 0s backoff in test for speed)
    let ok_resp = send_with_retries(|| client.get(&url), "mock", &[0, 0, 0, 0, 0]).await?;
    assert_eq!(ok_resp.status().as_u16(), 200);
    assert_eq!(attempts.load(Ordering::SeqCst), 3);

    // Exhausts all 5 retries (6 total attempts) and maps cleanly to a friendly UiError
    let err = send_with_retries(|| client.get(&url), "OpenRouter", &[0, 0, 0, 0, 0]).await.unwrap_err();
    let ui = UiError::from_raw(&err.to_string());
    assert_eq!(ui.badge, "UPSTREAM");
    assert!(ui.detail.contains("down"));
    assert_eq!(UiError::from_raw("OpenRouter timed out after 6 attempts").badge, "TIMEOUT");
    Ok(())
}

#[test]
fn canonical_session_ids_role_parsing_and_compact_cache_keys() {
    use mochi::bench_metrics::parse_session_role;
    use mochi::config::MochiConfig;
    use mochi::llm::compact_cache_key;

    let mut cfg = MochiConfig::for_workspace("/tmp/ws");
    cfg.project_id = Some("proj-12345678".into());
    cfg.conversation_id = Some("conv-abcdef01".into());

    let orch = cfg.session_id("orchestrator", "main");
    let spec = cfg.session_id("specifier", "main");
    let exec = cfg.session_id("executor", "verify_audit");
    let wr1 = format!("{}-wr-1", cfg.session_id("web_research", "specifier"));
    let wr_exec_a = format!("{}-wr-1", cfg.session_id("web_research", "exec-probe_a"));
    let wr_exec_b = format!("{}-wr-1", cfg.session_id("web_research", "exec-probe_b"));
    let fact = cfg.session_id("project_fact", "main");
    let judge = cfg.session_id("clone_verdict", "judge");

    assert_eq!(parse_session_role(&orch), "orchestrator");
    assert_eq!(parse_session_role(&spec), "specifier");
    assert_eq!(parse_session_role(&exec), "executor");
    assert_eq!(parse_session_role(&wr1), "web_research");
    assert_eq!(parse_session_role(&wr_exec_a), "web_research");
    assert_ne!(wr_exec_a, wr_exec_b, "parallel worktree Executors must not collide on web_research wr-1");
    assert_eq!(parse_session_role(&fact), "project_fact");
    assert_eq!(parse_session_role(&judge), "clone_verdict");
    assert_eq!(parse_session_role("mochi:global:ext:ext_router:my-skill"), "ext_router");

    // <= 64-char keys pass through verbatim; > 64-char keys hash deterministically to <= 64 chars
    assert_eq!(compact_cache_key(&spec), spec);
    let long_a = cfg.session_id("executor", "very_long_probe_name_exceeding_sixty_four_bytes_limit_a");
    let long_b = cfg.session_id("executor", "very_long_probe_name_exceeding_sixty_four_bytes_limit_b");
    assert!(long_a.len() > 64);
    let ka = compact_cache_key(&long_a);
    let kb = compact_cache_key(&long_b);
    assert!(ka.len() <= 64 && kb.len() <= 64);
    assert_eq!(ka, compact_cache_key(&long_a));
    assert_ne!(ka, kb);
}

#[tokio::test]
async fn parallel_web_research_and_project_fact_preserve_unique_sessions_and_stable_kv_prefix() -> Result<()> {
    use mochi::bench_metrics::CountingLlmClient;
    use mochi::config::MochiConfig;
    use mochi::ledger::{LivingLedger, Requirement, RequirementStatus};
    use mochi::openai_types::ToolChoice;
    use mochi::research::ProjectFactAgent;

    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    std::fs::create_dir_all(&ws)?;
    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.project_id = Some("p1".into());
    cfg.conversation_id = Some("c1".into());

    // 1. Parallel WebResearchAgent workers: distinct session_ids, role="web_research", stable prefix on budget synthesis
    let mut replies: Vec<ResponseItem> = Vec::new();
    // Worker 1 exhausts all 6 steps (unknown tool -> fast local echo) + 1 final synthesis turn
    for i in 0..6 {
        replies.push(ResponseItem::function_call(format!("c{i}"), "unknown_noop", "{}"));
    }
    replies.push(ResponseItem::assistant("Final synthesized report from wr-1."));
    // Worker 2 finishes in 1 turn
    replies.push(ResponseItem::assistant("Quick report from wr-2."));

    let mock_wr = Arc::new(MockLlmClient::new(replies));
    let counting_wr = Arc::new(CountingLlmClient::new(Arc::clone(&mock_wr) as Arc<dyn mochi::llm::LlmClient>));
    let tk = WebToolkit::new(tmp.path().join("data"), 19991, None);
    let mut mgr = WebResearchManager::new(
        Arc::clone(&counting_wr) as Arc<dyn mochi::llm::LlmClient>,
        "nvidia/nemotron-3.5-lightning:free".into(),
        tk,
        Some(tmp.path().join("research")),
    )
    .with_session_prefix(cfg.session_id("web_research", "specifier"));

    let id1 = mgr.spawn("step-budget plan", "bullets")?;
    let n1 = mgr.wait_for_next().await.expect("wr-1 notif");
    assert!(n1.ok && n1.research_id == id1 && n1.report.contains("wr-1"));

    let id2 = mgr.spawn("quick plan", "bullets")?;
    let n2 = mgr.wait_for_next().await.expect("wr-2 notif");
    assert!(n2.ok && n2.research_id == id2 && n2.report.contains("wr-2"));

    let wr_calls = mock_wr.recorded_calls();
    assert_eq!(wr_calls.len(), 8);
    // Distinct per-worker session_ids
    assert_eq!(wr_calls[0].session_id.as_deref(), Some("mochi:p1:c1:web_research:specifier-wr-1"));
    assert_eq!(wr_calls[6].session_id.as_deref(), Some("mochi:p1:c1:web_research:specifier-wr-1"));
    assert_eq!(wr_calls[7].session_id.as_deref(), Some("mochi:p1:c1:web_research:specifier-wr-2"));
    // Step-budget synthesis turn keeps exact same instructions + tools with ToolChoice::None (zero KV cache bust!)
    assert_eq!(wr_calls[6].instructions, wr_calls[0].instructions);
    assert_eq!(wr_calls[6].tools.len(), wr_calls[0].tools.len());
    assert_eq!(wr_calls[6].tool_choice, Some(ToolChoice::None));
    // BenchMetrics attributes every call to "web_research" (zero "anon") and reports prefix_stable == Some(true)
    let wr_traces = counting_wr.traces();
    assert!(wr_traces.iter().all(|t| t.session == "web_research"));
    assert!(wr_traces[1..7].iter().all(|t| t.prefix_stable == Some(true)), "all warm wr-1 turns including final synthesis must stay prefix-stable");

    // 2. ProjectFactAgent: static instructions across mutating LivingLedger + session_id="...:project_fact"
    let mock_fact = Arc::new(MockLlmClient::new(vec![
        ResponseItem::assistant("Answer one."),
        ResponseItem::assistant("Answer two."),
    ]));
    let counting_fact = Arc::new(CountingLlmClient::new(Arc::clone(&mock_fact) as Arc<dyn mochi::llm::LlmClient>));
    let mut fact_agent = ProjectFactAgent::new(&cfg, Arc::clone(&counting_fact) as Arc<dyn mochi::llm::LlmClient>);
    let _ = fact_agent.ask("What files exist?").await?;
    let mut ledger = LivingLedger::default();
    ledger.requirements.push(Requirement {
        id: "r1".into(), summary: "New requirement".into(), rationale: "Need it".into(),
        context: "Core".into(), stake: 8, status: RequirementStatus::Pending, probe_name: Some("p".into()),
    });
    ledger.save(cfg.ledger_path())?;
    let _ = fact_agent.ask("What changed?").await?;

    let fact_calls = mock_fact.recorded_calls();
    assert_eq!(fact_calls.len(), 2);
    assert_eq!(fact_calls[0].session_id.as_deref(), Some("mochi:p1:c1:project_fact:main"));
    assert_eq!(fact_calls[0].instructions, fact_calls[1].instructions, "LivingLedger updates must not mutate ProjectFactAgent instructions");
    let fact_traces = counting_fact.traces();
    assert!(fact_traces.iter().all(|t| t.session == "project_fact" && t.session_id == "mochi:p1:c1:project_fact:main"));
    assert_eq!(fact_traces[1].prefix_stable, Some(true));

    // 3. CountingLlmClient::decide_noul records canonical role + full session_id trace
    let mock_dec = Arc::new(MockLlmClient::new(Vec::<ResponseItem>::new()).with_decisions([(true, 0.94)]));
    let counting_dec = CountingLlmClient::new(mock_dec as Arc<dyn mochi::llm::LlmClient>);
    let sid = cfg.session_id("clone_verdict", "esc-req_7");
    let dec = counting_dec.decide_noul("perplexity/pplx-decider-v1.3:free", serde_json::json!("looks great"), "approve?", "yes", "no", Some(&sid)).await?;
    assert_eq!(dec, Some((true, 0.94)));
    let dec_traces = counting_dec.traces();
    assert_eq!(dec_traces.len(), 1);
    assert_eq!(dec_traces[0].session, "clone_verdict");
    assert_eq!(dec_traces[0].session_id, "mochi:p1:c1:clone_verdict:esc-req_7");
    Ok(())
}
