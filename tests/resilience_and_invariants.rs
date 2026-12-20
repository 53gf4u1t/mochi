use anyhow::Result;
use async_trait::async_trait;
use mochi::banner::{ExitReceipt, format_exit_receipt};
use mochi::system_log::{SystemEventKind, SystemLog, SystemLogLlmClient, TokenUsageTotals, read_system_log};
use mochi::circuit::{Appeal, AppealResolution, SpecifierAdjudicator};
use mochi::config::MochiConfig;
use mochi::embedder::Embedder;
use mochi::exa::{normalize_exa_category, rustxng_exa_overlay, search_exa};
use mochi::executor::{ExecutorLoop, ExecutorOutcome};
use mochi::ext_cli::{run_mcp_cli, run_plugin_cli, run_skill_cli};
use mochi::freehand::normalize_tool_calls;
use mochi::http_retry::{UiError, is_retryable_status};
use mochi::llm::{LlmClient, MockLlmClient, ModelResponse, ProviderClient, ResponseItem, ResponseRequest};
use mochi::probe::{CheckKind, ProbeRequest, ProbeSpec};
use mochi::research::research_tools;
use mochi::tools::{executor_tools, exploiter_tools, companion_tools, specifier_adjudicate_tools, specifier_tools, verdict_decider_tools};
use mochi::tui_sessions::format_relative_age;
use mochi::web_research::parent_web_research_tools;
use mochi::worktree::run_parallel_worktrees;
use serde_json::{Value, json};
use std::collections::HashSet;
use std::fs;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;
use tempfile::tempdir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

struct NoopSpec;
#[async_trait]
impl SpecifierAdjudicator for NoopSpec {
    async fn adjudicate(&self, _appeal: &Appeal) -> Result<AppealResolution> {
        Ok(AppealResolution::RejectAppeal { guidance: "fix".into() })
    }
}

/// Spawns a local scripted HTTP/1.1 server returning `(status_line, headers, body)` in sequence
/// while recording each raw request body for strict wire-protocol assertions.
async fn spawn_scripted_http(
    responses: Vec<(&'static str, &'static str, String)>,
) -> (String, Arc<std::sync::Mutex<Vec<String>>>, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let seen_bodies = Arc::new(std::sync::Mutex::new(Vec::new()));
    let hits = Arc::new(AtomicUsize::new(0));
    let (bodies_c, hits_c) = (Arc::clone(&seen_bodies), Arc::clone(&hits));
    tokio::spawn(async move {
        let mut queue = std::collections::VecDeque::from(responses);
        while !queue.is_empty() {
            let Ok((mut sock, _)) = listener.accept().await else { break; };
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            let mut expected_total = None;
            loop {
                let n = sock.read(&mut chunk).await.unwrap_or(0);
                if n == 0 { break; }
                buf.extend_from_slice(&chunk[..n]);
                if expected_total.is_none()
                    && let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n")
                {
                    let hdr = String::from_utf8_lossy(&buf[..pos]);
                    let cl: usize = hdr.lines()
                        .find(|l| l.to_ascii_lowercase().starts_with("content-length:"))
                        .and_then(|l| l.split(':').nth(1))
                        .and_then(|v| v.trim().parse().ok())
                        .unwrap_or(0);
                    expected_total = Some(pos + 4 + cl);
                }
                if let Some(tot) = expected_total && buf.len() >= tot { break; }
            }
            let req_str = String::from_utf8_lossy(&buf);
            if req_str.starts_with("GET ") && req_str.contains("/models") {
                let body = r#"{"data":[]}"#;
                let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
                let _ = sock.write_all(resp.as_bytes()).await;
                let _ = sock.shutdown().await;
                continue;
            }
            let Some((status, extra_hdr, body)) = queue.pop_front() else { break; };
            hits_c.fetch_add(1, Ordering::SeqCst);
            let req_body = req_str.split_once("\r\n\r\n").map(|(_, b)| b.to_string()).unwrap_or_default();
            bodies_c.lock().unwrap().push(req_body);
            let ct = if extra_hdr.to_ascii_lowercase().contains("content-type:") { "" } else { "Content-Type: application/json\r\n" };
            let resp = format!(
                "HTTP/1.1 {status}\r\n{ct}{extra_hdr}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = sock.write_all(resp.as_bytes()).await;
            let _ = sock.shutdown().await;
        }
    });
    (format!("http://{addr}"), seen_bodies, hits)
}

#[tokio::test]
async fn openrouter_retries_http200_error_body_and_truncated_json_and_fails_fast_on_401() -> Result<()> {
    // 1) HTTP 200 with OpenRouter {"error": ...}, then truncated JSON body, then valid Responses JSON -> recovers!
    let ok_json = json!({
        "model": "test/model:free",
        "status": "completed",
        "output": [{"type": "message", "role": "assistant", "content": "recovered"}],
        "usage": {"input_tokens": 100, "output_tokens": 12, "input_tokens_details": {"cached_tokens": 80}, "cost": 0.0}
    }).to_string();
    let (base, _bodies, hits) = spawn_scripted_http(vec![
        ("200 OK", "", r#"{"error":{"message":"Provider returned error","code":502}}"#.into()),
        ("200 OK", "", r#"{"output":[{"type":"message""#.into()),
        ("200 OK", "", ok_json),
    ]).await;
    let client = ProviderClient::with_endpoint("sk-test-key", format!("{base}/v1/responses"));
    let input = [ResponseItem::user("hi")];
    let resp = client.respond(ResponseRequest::new("test/model:free", &input)).await?;
    assert_eq!(resp.output_text(), "recovered");
    assert_eq!(resp.cached_tokens, 80);
    assert_eq!(hits.load(Ordering::SeqCst), 3, "must retry both 200-error and truncated-JSON bodies");

    // 2) HTTP 401 Unauthorized must fail fast (1 hit, ZERO retries) and produce clean UiError (no raw JSON)
    let (base401, _, hits401) = spawn_scripted_http(vec![
        ("401 Unauthorized", "", r#"{"error":{"message":"Invalid API key provided"}}"#.into()),
        ("200 OK", "", r#"{"output":[]}"#.into()),
    ]).await;
    let client401 = ProviderClient::with_endpoint("sk-bad", format!("{base401}/v1/responses"));
    let err = client401.respond(ResponseRequest::new("test/model", &input)).await.unwrap_err();
    assert_eq!(hits401.load(Ordering::SeqCst), 1, "401 must NEVER retry");
    let ui_err = UiError::from_raw(&err.to_string());
    assert_eq!(ui_err.badge, "AUTH");
    assert!(ui_err.detail.contains("Invalid API key"), "detail={}", ui_err.detail);
    assert!(!ui_err.detail.contains("{\"error\""), "must strip raw JSON from UiError");
    assert!(!is_retryable_status(400) && !is_retryable_status(401) && !is_retryable_status(403) && !is_retryable_status(404));
    assert!(is_retryable_status(408) && is_retryable_status(429) && is_retryable_status(502) && is_retryable_status(503));
    Ok(())
}

#[tokio::test]
async fn openrouter_downgrades_unsupported_cache_control_and_caches_per_model() -> Result<()> {
    let ok = json!({"model":"anthropic/test","output":[{"type":"message","role":"assistant","content":"ok"}],"usage":{"input_tokens":10,"output_tokens":2}}).to_string();
    let (base, bodies, hits) = spawn_scripted_http(vec![
        ("400 Bad Request", "", r#"{"error":{"message":"Unknown parameter: cache_control"}}"#.into()),
        ("200 OK", "", ok.clone()),
        ("200 OK", "", ok),
    ]).await;
    let client = ProviderClient::with_endpoint("sk-test", format!("{base}/v1/responses"));
    let input = [ResponseItem::user("hello")];
    let r1 = client.respond(ResponseRequest::new("anthropic/test", &input)).await?;
    assert_eq!(r1.output_text(), "ok");
    let r2 = client.respond(ResponseRequest::new("anthropic/test", &input)).await?;
    assert_eq!(r2.output_text(), "ok");
    assert_eq!(hits.load(Ordering::SeqCst), 3, "call1 retries once without cache_control; call2 sends once");
    let reqs = bodies.lock().unwrap();
    assert!(reqs[0].contains("cache_control"), "first call tries cache_control");
    assert!(!reqs[1].contains("cache_control"), "retry drops cache_control");
    assert!(!reqs[2].contains("cache_control"), "subsequent call remembers downgrade");
    Ok(())
}

#[tokio::test]
async fn openrouter_parses_incomplete_max_output_tokens_and_executor_recovers_cleanly() -> Result<()> {
    // 1) Verify ResponsesApiResp parses status="incomplete" + incomplete_details.reason
    let trunc_json = json!({
        "model": "reasoner:free",
        "status": "incomplete",
        "incomplete_details": {"reason": "max_output_tokens"},
        "output": [{"type": "reasoning", "id": "r1", "summary": []}],
        "usage": {"input_tokens": 500, "output_tokens": 16384}
    }).to_string();
    let (base, bodies, _) = spawn_scripted_http(vec![("200 OK", "", trunc_json)]).await;
    let client = ProviderClient::with_endpoint("sk-test", format!("{base}/v1/responses"));
    let resp = client.respond(ResponseRequest::new("reasoner:free", &[ResponseItem::user("solve")])).await?;
    assert_eq!(resp.incomplete_reason.as_deref(), Some("max_output_tokens"));
    assert!(!bodies.lock().unwrap()[0].contains("max_output_tokens"), "omitted cap must not serialize max_output_tokens");

    // 2) Verify ExecutorLoop recovers when turn 1 is incomplete reasoning-only (drops dead stub, nudges concisely)
    struct IncompleteOnceLlm { n: AtomicUsize, seen: std::sync::Mutex<Vec<Vec<ResponseItem>>> }
    #[async_trait]
    impl LlmClient for IncompleteOnceLlm {
        async fn respond(&self, req: ResponseRequest<'_>) -> Result<ModelResponse> {
            self.seen.lock().unwrap().push(req.input.to_vec());
            let k = self.n.fetch_add(1, Ordering::SeqCst);
            if k == 0 {
                Ok(ModelResponse {
                    output: vec![ResponseItem::Reasoning { id: Some("dead_stub".into()), summary: vec![], content: None, encrypted_content: None }],
                    input_tokens: 200, cached_tokens: 0, output_tokens: 16384, reasoning_tokens: 16384, cost_usd: 0.0,
                    model: req.model.into(), routed_model: None, incomplete_reason: Some("max_output_tokens".into()),
                })
            } else if k == 1 {
                Ok(ModelResponse {
                    output: vec![
                        ResponseItem::function_call("p1", "plan", mochi::protocol::sample_plan_json(false, &[])),
                        ResponseItem::function_call("b1", "bash", r#"{"command":"echo ok","timeout_sec":5,"reason":"inspect workspace after recovery"}"#),
                    ],
                    input_tokens: 220, cached_tokens: 180, output_tokens: 40, reasoning_tokens: 0, cost_usd: 0.0,
                    model: req.model.into(), routed_model: None, incomplete_reason: None,
                })
            } else {
                Ok(ModelResponse {
                    output: vec![
                        ResponseItem::function_call("p2", "plan", mochi::protocol::sample_plan_json(true, &[])),
                        ResponseItem::function_call("c1", "done", r#"{"summary":"Completed task cleanly after recovery","reason":"verified completion with zero remaining work"}"#),
                    ],
                    input_tokens: 260, cached_tokens: 200, output_tokens: 40, reasoning_tokens: 0, cost_usd: 0.0,
                    model: req.model.into(), routed_model: None, incomplete_reason: None,
                })
            }
        }
        async fn decide_batch(
            &self,
            _model: &str,
            _state: Value,
            questions: &[mochi::llm::DecisionChoice<'_>],
            _session_id: Option<&str>,
        ) -> Result<Option<mochi::llm::DecisionBatch>> {
            Ok(Some(mochi::llm::DecisionBatch::from_scores(
                questions.iter().map(|q| (q.id.to_string(), 0.95)).collect(),
            )))
        }
    }
    let dir = tempdir()?;
    let cfg = MochiConfig::for_workspace(dir.path());
    let llm = IncompleteOnceLlm { n: AtomicUsize::new(0), seen: std::sync::Mutex::new(vec![]) };
    let spec = ProbeSpec { name: "p".into(), summary: None, context: None, spec_code: String::new(), probe_dir: None, probe_source_path: None, probe_binary: None, probe_source_hash: None, constraints: vec![], requests: vec![] };
    let mut exec = ExecutorLoop::new(&cfg, &llm, vec![spec], None, &NoopSpec);
    let out = exec.run("task", &mut |_| {}).await?;
    assert!(matches!(out, ExecutorOutcome::Done { .. }));
    let turn2_input = &llm.seen.lock().unwrap()[1];
    let serialized = serde_json::to_string(turn2_input)?;
    assert!(!serialized.contains("dead_stub"), "truncated reasoning-only stub must NOT pollute transcript");
    assert!(serialized.contains("max_output_tokens"), "must nudge concisely about max_output_tokens");
    Ok(())
}

#[tokio::test]
async fn bench_metrics_detects_prefix_breaks_and_accounts_failed_llm_wait() -> Result<()> {
    struct FailOn4thLlm { n: AtomicUsize }
    #[async_trait]
    impl LlmClient for FailOn4thLlm {
        async fn respond(&self, req: ResponseRequest<'_>) -> Result<ModelResponse> {
            let k = self.n.fetch_add(1, Ordering::SeqCst);
            if k == 3 {
                tokio::time::sleep(Duration::from_millis(40)).await;
                anyhow::bail!("simulated upstream timeout");
            }
            let cached = if k == 0 { 0 } else if k == 1 { 800 } else { 0 };
            Ok(ModelResponse {
                output: vec![ResponseItem::assistant("ok")],
                input_tokens: 1000, cached_tokens: cached, output_tokens: 10, reasoning_tokens: 4, cost_usd: 0.001,
                model: req.model.into(), routed_model: None, incomplete_reason: None,
            })
        }
    }
    let tmp_sink = tempdir()?;
    let live_path = tmp_sink.path().join("system.jsonl");
    let sys_log = Arc::new(SystemLog::new(Some(live_path.clone()), None));
    let counter = SystemLogLlmClient::with_shared_and_log(
        Arc::new(FailOn4thLlm { n: AtomicUsize::new(0) }),
        Arc::new(std::sync::Mutex::new(TokenUsageTotals::default())),
        sys_log,
    )
    .with_run_context(std::time::Instant::now(), "m".into(), tmp_sink.path().to_path_buf(), None, None);
    let i1 = [ResponseItem::user("a")];
    let i2 = [ResponseItem::user("a"), ResponseItem::assistant("ok"), ResponseItem::user("b")];
    let i3 = [ResponseItem::user("MUTATED_PREFIX"), ResponseItem::assistant("ok"), ResponseItem::user("b")];

    counter.respond(ResponseRequest::new("m", &i1).with_instructions("sys").with_session_id("s:exec")).await?;
    counter.respond(ResponseRequest::new("m", &i2).with_instructions("sys").with_session_id("s:exec")).await?;
    counter.respond(ResponseRequest::new("m", &i3).with_instructions("sys").with_session_id("s:exec")).await?;
    assert!(counter.respond(ResponseRequest::new("m", &i3).with_instructions("sys").with_session_id("s:exec")).await.is_err());

    let traces = counter.traces();
    assert_eq!(traces.len(), 4, "3 ok calls + 1 failed call trace");
    assert_eq!(traces[0].prefix_stable, None, "call 1 is cold");
    assert_eq!(traces[1].prefix_stable, Some(true), "append-only call 2 must be prefix-stable");
    assert_eq!(traces[2].prefix_stable, Some(false), "mutated prefix on call 3 must trip prefix_breaks");
    assert!(traces[3].error.as_deref().unwrap_or("").contains("simulated upstream timeout"));
    let snap = counter.snapshot();
    assert_eq!(snap.reasoning_tokens, 12);
    assert_eq!(snap.failed_calls, 1);
    assert!(snap.llm_wait_ms >= 35, "failed call wait time must count toward llm_wait_ms, got {}", snap.llm_wait_ms);
    let logged = read_system_log(&live_path)?;
    let last_summary = logged.iter().rev().find_map(|e| match &e.kind {
        SystemEventKind::RunSummary(s) => Some(s),
        _ => None,
    }).expect("live RunSummary in system.jsonl");
    assert_eq!(last_summary.outcome, "in_progress");
    assert_eq!(last_summary.llm_calls, 3);
    assert_eq!(last_summary.failed_calls, 1);
    assert_eq!(last_summary.reasoning_tokens, 12);
    Ok(())
}

#[test]
fn freehand_sanitizes_truncated_tool_json_and_all_tool_schemas_are_openai_strict() {
    // 1) Truncated JSON arguments must be sanitized in BOTH returned calls and transcript output items
    let broken = ModelResponse {
        output: vec![ResponseItem::function_call("c1", "bash", r#"{"command":"echo hi"#)],
        ..Default::default()
    };
    let (items, calls) = normalize_tool_calls(&broken);
    assert_eq!(calls.len(), 1);
    assert!(serde_json::from_str::<Value>(&calls[0].2).is_ok(), "returned args must be valid JSON");
    if let ResponseItem::FunctionCall { arguments, .. } = &items[0] {
        assert!(serde_json::from_str::<Value>(arguments).is_ok(), "transcript args must be valid JSON");
    } else {
        panic!("expected FunctionCall item");
    }

    // 2) Every registered agent toolset must satisfy OpenAI strict function-calling schema invariants
    let suites = [
        ("companion_interactive", companion_tools(false, true)),
        ("companion_headless", companion_tools(true, true)),
        ("specifier", specifier_tools()),
        ("verdict", verdict_decider_tools()),
        ("adjudicate", specifier_adjudicate_tools()),
        ("executor", executor_tools()),
        ("exploiter", exploiter_tools()),
        ("research", research_tools()),
        ("web_parent_companion", parent_web_research_tools(true)),
        ("web_parent_worker", parent_web_research_tools(false)),
    ];
    for (suite_name, tools) in suites {
        let mut names = HashSet::new();
        for t in &tools {
            assert!(!t.name.is_empty() && !t.description.is_empty(), "{suite_name}: empty tool name/desc");
            assert!(names.insert(t.name.clone()), "{suite_name}: duplicate tool '{}'", t.name);
            assert_eq!(
                t.strict,
                mochi::openai_types::schema_is_openai_strict(&t.parameters),
                "{suite_name}.{}: `strict` must accurately match schema strictness",
                t.name
            );
            assert_eq!(t.parameters.get("additionalProperties"), Some(&Value::Bool(false)), "{suite_name}.{}: additionalProperties must be false", t.name);
            let props = t.parameters.get("properties").and_then(Value::as_object).expect("properties object");
            let req: HashSet<&str> = t.parameters.get("required").and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
            for r in &req {
                assert!(props.contains_key(*r), "{suite_name}.{}: required key '{r}' missing from properties", t.name);
            }
            assert!(t.strict, "{suite_name}.{}: all Mochi tools must satisfy OpenAI strict mode", t.name);
            for k in props.keys() {
                assert!(
                    req.contains(k.as_str()),
                    "{suite_name}.{}: strict schema must list every property '{k}' in `required` (use nullable [\"T\",\"null\"] or [] for optional values)",
                    t.name
                );
            }
        }
    }
}

#[tokio::test]
async fn exa_routing_overlay_and_cost_control_invariants() -> Result<()> {
    // 1) RustXNG Exa overlay MUST exclude `it` and `science` ($0 free engines) and use `lite` + `highlights`
    assert!(rustxng_exa_overlay(false).is_empty());
    let ov = rustxng_exa_overlay(true);
    assert!(ov.contains("search_type = \"lite\"") && ov.contains("content_mode = \"highlights\""));
    assert!(ov.contains("\"general\"") && ov.contains("\"news\""));
    assert!(!ov.contains("\"it\"") && !ov.contains("\"science\""), "must keep it/science on free RustXNG");
    assert!(!ov.contains("deep") && !ov.contains("/answer"));

    assert_eq!(normalize_exa_category(Some("Research Paper")), Some("research paper"));
    assert_eq!(normalize_exa_category(Some("company")), Some("company"));
    assert_eq!(normalize_exa_category(Some("it")), None);

    // 2) Live wire check against local HTTP server: fresh=false -> lite, fresh=true -> auto + maxAgeHours=0, limit clamped <= 10
    let ok = json!({"results": [{"title": "Doc", "url": "https://example.com", "highlights": ["hello"]}]}).to_string();
    let (base, bodies, _) = spawn_scripted_http(vec![("200 OK", "", ok.clone()), ("200 OK", "", ok)]).await;
    let http = reqwest::Client::new();
    let hits1 = search_exa(&http, &format!("{base}/search"), "exa-key", "rust async", 99, false, None).await?;
    assert_eq!(hits1.len(), 1);
    let _hits2 = search_exa(&http, &format!("{base}/search"), "exa-key", "cve today", 5, true, Some("news")).await?;
    let reqs = bodies.lock().unwrap();
    let b1: Value = serde_json::from_str(&reqs[0])?;
    let b2: Value = serde_json::from_str(&reqs[1])?;
    assert_eq!(b1["type"], "lite");
    assert_eq!(b1["numResults"], 10, "must clamp numResults <= 10");
    assert!(b1["contents"].get("highlights").is_some() && b1["contents"].get("summary").is_none());
    assert!(b1["contents"].get("maxAgeHours").is_none());
    assert_eq!(b2["type"], "auto");
    assert_eq!(b2["contents"]["maxAgeHours"], 0);
    assert_eq!(b2["category"], "news");
    Ok(())
}

#[cfg(unix)]
#[test]
fn ragd_uds_permissions_concurrency_malformed_rpc_and_idle_exit() -> Result<()> {
    use std::io::{BufRead, BufReader, Write};
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::net::UnixStream;

    struct EchoEmb;
    impl Embedder for EchoEmb {
        fn dim(&self) -> usize { 4 }
        fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            Ok(texts.iter().map(|t| vec![t.len() as f32, 0.25, 0.5, 1.0]).collect())
        }
    }

    let dir = tempdir()?;
    let sock = dir.path().join("run").join("ragd.sock");
    let sock_srv = sock.clone();
    let srv = std::thread::spawn(move || {
        mochi::ragd::serve_embedder_on_socket(&sock_srv, &EchoEmb, Duration::from_millis(300))
    });
    for _ in 0..50 { if sock.exists() { break; } std::thread::sleep(Duration::from_millis(10)); }
    assert!(sock.exists());

    // 1) Security invariant: socket mode MUST be owner-only 0600
    let mode = fs::metadata(&sock)?.permissions().mode() & 0o777;
    assert_eq!(mode, 0o600, "ragd.sock must be 0600, got {:o}", mode);

    // 2) Malformed RPC must return ok=false and NOT crash the daemon
    {
        let mut s = UnixStream::connect(&sock)?;
        s.write_all(b"{not-valid-json\n")?;
        let mut line = String::new();
        BufReader::new(s).read_line(&mut line)?;
        let v: Value = serde_json::from_str(line.trim())?;
        assert_eq!(v["ok"], false);
    }

    // 3) 6 concurrent UDS clients embedding simultaneously
    let mut handles = Vec::new();
    for i in 0..6usize {
        let sp = sock.clone();
        handles.push(std::thread::spawn(move || {
            let cli = mochi::ragd::SharedEmbedder::for_socket(sp, 4);
            let txt = "a".repeat(i + 3);
            let vecs = cli.embed_batch(&[txt]).unwrap();
            assert_eq!(vecs[0][0], (i + 3) as f32);
        }));
    }
    for h in handles { h.join().unwrap(); }

    // 4) Idle auto-exit must cleanly terminate server and unlink socket (0 MB idle RAM)
    std::thread::sleep(Duration::from_millis(450));
    srv.join().unwrap()?;
    assert!(!sock.exists(), "ragd must unlink socket after idle exit");
    Ok(())
}

#[tokio::test]
async fn worktree_monorepo_subdir_isolation_and_post_merge_regression_check() -> Result<()> {
    use std::process::Command;

    // 1) Monorepo subdirectory: --workspace <repo>/packages/sub must isolate worktree CWD to <wt>/packages/sub
    let dir = tempdir()?;
    let repo = dir.path();
    let sub = repo.join("packages").join("sub");
    fs::create_dir_all(&sub)?;
    assert!(Command::new("git").args(["init", "-q"]).current_dir(repo).status()?.success());
    fs::write(sub.join("base.txt"), "init\n")?;
    assert!(Command::new("git").args(["add", "-A"]).current_dir(repo).status()?.success());
    assert!(Command::new("git").args(["-c", "user.name=T", "-c", "user.email=t@t", "commit", "-q", "-m", "init"]).current_dir(repo).status()?.success());

    let cfg = MochiConfig::for_workspace(&sub);
    let probes = vec![
        (None, ProbeSpec { name: "sub_p".into(), summary: None, context: None, spec_code: String::new(), probe_dir: None, probe_source_path: None, probe_binary: None, probe_source_hash: None, constraints: vec![], requests: vec![] }),
    ];
    let llm = Arc::new(MockLlmClient::new([
        vec![
            ResponseItem::function_call("p1", "plan", mochi::protocol::sample_plan_json(false, &[])),
            ResponseItem::function_call("b1", "bash", r#"{"command":"pwd > where.txt && echo ok > out.txt","timeout_sec":5,"reason":"record subdir CWD and deliverable"}"#),
        ],
        vec![
            ResponseItem::function_call("p2", "plan", mochi::protocol::sample_plan_json(true, &[])),
            ResponseItem::function_call("d1", "done", r#"{"summary":"sub done cleanly","reason":"created out.txt and where.txt inside monorepo subdir"}"#),
        ],
    ]));
    let results = run_parallel_worktrees(&cfg, llm, probes, None, Arc::new(NoopSpec), "write in subdir", 1, None, None, None).await?;
    assert!(results[0].merged);
    assert!(sub.join("out.txt").exists(), "file must merge into packages/sub/out.txt, not repo root");
    assert!(!repo.join("out.txt").exists(), "must NOT write into repo root");
    let ran_in = fs::read_to_string(sub.join("where.txt"))?;
    assert!(ran_in.trim().ends_with("packages/sub"), "worktree executor CWD must end in packages/sub, got: {ran_in}");
    Ok(())
}

#[tokio::test]
async fn probe_defaults_banner_receipt_relative_age_and_ext_cli_contracts() -> Result<()> {
    // 1) ProbeSpec JSON omitting `check` and `spec_code` must default cleanly to RustCheck + ""
    let spec: ProbeSpec = serde_json::from_str(r#"{"name":"minimal","requests":[{"id":"r1","action":"run","stake":7}]}"#)?;
    assert!(matches!(spec.requests[0].check, CheckKind::RustCheck));
    assert_eq!(spec.requests[0].spec_code, "");
    assert!(spec.requests[0].is_high_stake());
    let low = ProbeRequest { id: "r2".into(), spec_code: "".into(), action: "a".into(), payload: Value::Null, expected: Value::Null, visibility: mochi::probe::CaseVisibility::Public, intermediate_cleanup: None, timeout_sec: 15, timeout_ms: None, stake: 6, check: CheckKind::RustCheck };
    assert!(!low.is_high_stake());

    // 2) ExitReceipt MUST include resume command + tokens/cache, and NEVER show "Probes "
    let usage = TokenUsageTotals { llm_calls: 4, input_tokens: 12_500, cached_tokens: 10_000, output_tokens: 600, cost_usd: 0.0123, llm_wait_ms: 3000, ..Default::default() };
    let receipt = format_exit_receipt(&ExitReceipt {
        project_name: "mochi", conv_title: "perf", conv_id: Some("conv-abc123"),
        elapsed: Duration::from_secs(75), turns: 3, usage: &usage,
    }, false);
    assert!(receipt.contains("mochi --resume conv-abc123"));
    assert!(receipt.contains("80% cached"));
    assert!(!receipt.contains("Probes "), "Probes X/Y must not appear in exit receipt");

    // 3) Relative age edge cases (including future clock skew)
    assert_eq!(format_relative_age(100_000, 100_000), "just now");
    assert_eq!(format_relative_age(200_000, 100_000), "just now");
    assert_eq!(format_relative_age(0, 60_000), "1m ago");
    assert_eq!(format_relative_age(0, 3_600_000), "1h ago");
    assert_eq!(format_relative_age(0, 86_400_000 * 3), "3d ago");

    // 4) ext_cli typed clap subcommands (`skill list`, `mcp list`, `plugin list`, unknown skill enable error) in isolated tempdir
    let tmp = tempdir()?;
    let (ws, cfg_d, data_d) = (tmp.path().join("ws"), tmp.path().join("cfg"), tmp.path().join("data"));
    fs::create_dir_all(&ws)?;
    run_skill_cli(Some(mochi::ext_cli::SkillCommands::List), &ws, &cfg_d, &data_d).await?;
    run_mcp_cli(Some(mochi::ext_cli::McpCommands::List), &ws, &cfg_d, &data_d).await?;
    run_plugin_cli(Some(mochi::ext_cli::PluginCommands::List), &ws, &cfg_d, &data_d).await?;
    assert!(run_skill_cli(Some(mochi::ext_cli::SkillCommands::Enable { name: "nonexistent-skill".into() }), &ws, &cfg_d, &data_d).await.is_err());
    Ok(())
}

#[test]
fn cross_platform_clone_runtime_backends_daemon_lifecycle_and_no_cpu_training() -> Result<()> {
    use mochi::setup::ensure_clone_runtime_dir;
    use std::process::Command;
    let tmp = tempdir()?;
    let clone_dir = ensure_clone_runtime_dir(tmp.path())?;
    let pyproject = fs::read_to_string(clone_dir.join("pyproject.toml"))?;
    assert!(pyproject.contains("mlx = ["), "mlx extra must exist");
    assert!(pyproject.contains("cuda = ["), "cuda extra must exist");
    assert!(!pyproject.contains("\ncpu = ["), "CPU PyTorch extra must not exist");

    let serve_py = clone_dir.join("serve_clone.py");
    let train_py = clone_dir.join("train_clone.py");
    let run_py = |args: &[&str]| -> Result<Value> {
        let out = Command::new("python3").args(args).output()?;
        assert!(out.status.success(), "python3 {:?} failed: {}", args, String::from_utf8_lossy(&out.stderr));
        Ok(serde_json::from_slice(&out.stdout)?)
    };

    // 1) MLX backend resolves optiq serve + --adapter
    let v_mlx = run_py(&[serve_py.to_str().unwrap(), "--backend", "mlx", "--adapter", "/tmp/a", "--dry-run"])?;
    assert_eq!(v_mlx["backend"], "mlx");
    let cmd_mlx: Vec<&str> = v_mlx["command"].as_array().unwrap().iter().filter_map(|x| x.as_str()).collect();
    assert_eq!(&cmd_mlx[0..2], &["optiq", "serve"]);
    assert!(cmd_mlx.windows(2).any(|w| w == ["--adapter", "/tmp/a"]));

    // 2) llama-server backend resolves GGUF model + --lora
    let v_llama = run_py(&[serve_py.to_str().unwrap(), "--backend", "llamacpp", "--adapter", "/tmp/a.gguf", "--dry-run"])?;
    assert_eq!(v_llama["backend"], "llamacpp");
    let cmd_llama: Vec<&str> = v_llama["command"].as_array().unwrap().iter().filter_map(|x| x.as_str()).collect();
    assert_eq!(cmd_llama[0], "llama-server");
    assert!(cmd_llama.windows(2).any(|w| w == ["--lora", "/tmp/a.gguf"]));
    assert!(!cmd_llama.contains(&"-ngl"));

    // 3) CUDA without PEFT adapter uses llama-server -ngl 99
    let v_cuda = run_py(&[serve_py.to_str().unwrap(), "--backend", "cuda", "--dry-run"])?;
    let cmd_cuda: Vec<&str> = v_cuda["command"].as_array().unwrap().iter().filter_map(|x| x.as_str()).collect();
    assert_eq!(cmd_cuda[0], "llama-server");
    assert!(cmd_cuda.windows(2).any(|w| w == ["-ngl", "99"]));

    // 4) CUDA with PEFT safetensors adapter routes to built-in CUDA PEFT server with HF base model
    let peft_dir = tmp.path().join("peft_adapter");
    fs::create_dir_all(&peft_dir)?;
    fs::write(peft_dir.join("adapter_config.json"), r#"{"peft_type":"LORA"}"#)?;
    let v_peft = run_py(&[serve_py.to_str().unwrap(), "--backend", "cuda", "--model", "mlx-community/Qwen3.5-2B-OptiQ-4bit", "--adapter", peft_dir.to_str().unwrap(), "--dry-run"])?;
    assert_eq!(v_peft["model"], "Qwen/Qwen3.5-2B");
    let cmd_peft: Vec<&str> = v_peft["command"].as_array().unwrap().iter().filter_map(|x| x.as_str()).collect();
    assert!(cmd_peft.iter().any(|s| s.ends_with("serve_clone.py")));

    // 5) Real managed daemon PID lifecycle (--status, --stop terminating a real dummy child, stale PID cleanup)
    let pid_file = tmp.path().join("run/clone_server.pid");
    let st0 = run_py(&[serve_py.to_str().unwrap(), "--status", "--port", "59997", "--pid-file", pid_file.to_str().unwrap()])?;
    assert_eq!(st0["running"], false);
    let mut sleeper = Command::new("python3").args(["-c", "import time; time.sleep(30)"]).spawn()?;
    fs::create_dir_all(pid_file.parent().unwrap())?;
    fs::write(&pid_file, sleeper.id().to_string())?;
    let st1 = run_py(&[serve_py.to_str().unwrap(), "--status", "--port", "59997", "--pid-file", pid_file.to_str().unwrap()])?;
    assert_eq!(st1["running"], true);
    assert_eq!(st1["pid"], sleeper.id());
    let stop1 = run_py(&[serve_py.to_str().unwrap(), "--stop", "--pid-file", pid_file.to_str().unwrap()])?;
    assert_eq!(stop1["stopped"], true);
    assert!(!pid_file.exists(), "--stop must remove PID file");
    let _ = sleeper.wait();

    // 6) train_clone.py dry-run across MLX, CUDA, and non-GPU refusal (never fakes CPU PyTorch training)
    let ds = tmp.path().join("clone_training.jsonl");
    fs::write(&ds, "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"assistant\",\"content\":\"ok\"}],\"source\":\"qa\"}\n")?;
    let t_mlx = run_py(&[train_py.to_str().unwrap(), "--dataset", ds.to_str().unwrap(), "--backend", "mlx", "--dry-run"])?;
    assert_eq!(t_mlx["status"], "dry_run_ok");
    assert_eq!(t_mlx["config"]["backend"], "mlx");
    assert_eq!(t_mlx["config"]["load_in_4bit"], true);

    let t_cuda = run_py(&[train_py.to_str().unwrap(), "--dataset", ds.to_str().unwrap(), "--backend", "cuda", "--dry-run"])?;
    assert_eq!(t_cuda["status"], "dry_run_ok");
    assert_eq!(t_cuda["config"]["backend"], "cuda");
    assert_eq!(t_cuda["config"]["base_model"], "Qwen/Qwen3.5-2B");
    assert_eq!(t_cuda["config"]["load_in_4bit"], true);

    let sim_cpu = Command::new("python3")
        .args(["-c", &format!(
            "import sys, platform, shutil; sys.path.insert(0, {:?}); import train_clone; \
             platform.system = lambda: 'Linux'; platform.machine = lambda: 'x86_64'; shutil.which = lambda _: None; \
             assert train_clone.detect_backend('auto') == 'unsupported'; \
             sys.argv = ['train_clone.py', '--dataset', {:?}, '--dry-run']; train_clone.main()",
            clone_dir.to_str().unwrap(), ds.to_str().unwrap()
        )])
        .output()?;
    assert!(sim_cpu.status.success(), "non-GPU refusal failed: {}", String::from_utf8_lossy(&sim_cpu.stderr));
    let v_unsup: Value = serde_json::from_slice(&sim_cpu.stdout)?;
    assert_eq!(v_unsup["status"], "unsupported");
    assert!(v_unsup["reason"].as_str().unwrap().contains("RAG"));
    Ok(())
}

#[tokio::test]
async fn multimodal_media_dedup_vl_embedder_ragd_rpc_unified_judge_and_qlora_vision_jsonl() -> Result<()> {
    use mochi::clone::{CloneBackend, CloneJudge, ConfidenceDecision};
    use mochi::clone_data::record_escalation_verdict_with_media;
    use mochi::media::{encode_base64, ingest_image_ref, ingest_images_from_json, media_dir, resolve_media_to_base64, store_image_bytes};
    use mochi::rag::RagStore;
    use mochi::ragd::{SharedEmbedder, serve_embedder_on_socket};
    use mochi::vl_embedder::{QWEN3_VL_GGUF_FILE, QWEN3_VL_MMPROJ_FILE, Qwen3VlEmbedder};
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::path::Path;
    use std::process::Command;

    let tmp = tempdir()?;
    let data_dir = tmp.path();

    // 1) Content-addressed BLAKE3 media deduplication: pasting same image 3 ways stores EXACTLY 1 file!
    let png_bytes = [0x89u8, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 1, 2, 3, 4];
    let jpg_bytes = [0xFFu8, 0xD8, 0xFF, 0xE0, 9, 8, 7];
    let raw_file = tmp.path().join("shot.png");
    fs::write(&raw_file, png_bytes)?;
    let data_url = format!("data:image/png;base64,{}", encode_base64(&png_bytes));
    let k1 = store_image_bytes(data_dir, &png_bytes, Some("png"))?;
    let k2 = ingest_image_ref(data_dir, raw_file.to_str().unwrap()).unwrap();
    let k3 = ingest_image_ref(data_dir, &data_url).unwrap();
    assert_eq!(k1, k2);
    assert_eq!(k2, k3);
    assert!(k1.starts_with("media/") && k1.ends_with(".png"));
    let k_jpg = store_image_bytes(data_dir, &jpg_bytes, Some("png"))?; // magic bytes override wrong hint
    assert!(k_jpg.ends_with(".jpg"));
    assert_eq!(fs::read_dir(media_dir(data_dir))?.count(), 2, "must deduplicate identical images into 1 file");

    let nested = serde_json::json!({"a": raw_file.display().to_string(), "b": [data_url, k1.clone()]});
    assert_eq!(ingest_images_from_json(data_dir, &nested), vec![k1.clone()]);

    // 2) Qwen3-VL-Embedding-2B RAM-optimized llama-server args + live HTTP /embedding contract + Matryoshka L2 + cache
    let args = Qwen3VlEmbedder::build_server_args(Path::new(QWEN3_VL_GGUF_FILE), Path::new(QWEN3_VL_MMPROJ_FILE), 9191);
    for flag in ["--embedding", "--pooling", "last", "--ctx-size", "2048", "--parallel", "1", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--flash-attn", "on", "--image-max-tokens", "256", "--no-warmup"] {
        assert!(args.iter().any(|a| a == flag), "missing RAM-opt flag {flag}");
    }
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let addr = listener.local_addr()?.to_string();
    let seen_bodies: Arc<std::sync::Mutex<Vec<Value>>> = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen_bg = Arc::clone(&seen_bodies);
    let srv = std::thread::spawn(move || {
        for _ in 0..2 {
            let Ok((mut s, _)) = listener.accept() else { break };
            let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
            let mut raw = Vec::new();
            let mut chunk = [0u8; 4096];
            while let Ok(n) = s.read(&mut chunk) {
                if n == 0 { break; }
                raw.extend_from_slice(&chunk[..n]);
                if let Some(idx) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                    let head = String::from_utf8_lossy(&raw[..idx]);
                    let cl: usize = head.lines().find_map(|l| l.to_ascii_lowercase().strip_prefix("content-length:").and_then(|v| v.trim().parse().ok())).unwrap_or(0);
                    if raw.len() >= idx + 4 + cl {
                        if let Ok(v) = serde_json::from_slice::<Value>(&raw[idx + 4..idx + 4 + cl]) {
                            seen_bg.lock().unwrap().push(v);
                        }
                        break;
                    }
                }
            }
            let body = r#"[{"index":0,"embedding":[[3.0,4.0,0.0,0.0,0.0,0.0,0.0,0.0,99.0,99.0]]}]"#;
            let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
        }
    });
    let vl = Qwen3VlEmbedder::for_endpoint(&addr, 8);
    let b64 = resolve_media_to_base64(data_dir, &k1).unwrap();
    let v1 = vl.embed_multimodal_document("Dark navbar", std::slice::from_ref(&b64))?;
    let v1_cached = vl.embed_multimodal_document("Dark navbar", std::slice::from_ref(&b64))?; // cache hit!
    let v2 = vl.embed_multimodal_query("Dark navbar", std::slice::from_ref(&b64))?;
    let _ = srv.join();
    assert_eq!(v1, v1_cached);
    assert_eq!(v1.len(), 8, "Matryoshka truncation to 8 dims");
    let norm: f32 = v1.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-4, "must L2 normalize after truncation (norm={norm})");
    assert!((v2[0] - 0.6).abs() < 1e-4 && (v2[1] - 0.8).abs() < 1e-4);
    {
        let bodies = seen_bodies.lock().unwrap();
        assert_eq!(bodies.len(), 2, "second identical doc call must hit cache");
        assert!(bodies[0]["content"]["prompt_string"].as_str().unwrap().contains("(__media__)"));
        assert_eq!(bodies[0]["content"]["multimodal_data"][0], b64);
    }

    // 3) Multimodal ragd UDS RPC + RagStore media_json round-trip + Unified Judge visual precedent recall
    struct MmSpyEmbedder(Arc<std::sync::Mutex<usize>>);
    impl Embedder for MmSpyEmbedder {
        fn dim(&self) -> usize { 8 }
        fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> { Ok(texts.iter().map(|_| vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]).collect()) }
        fn embed_multimodal_document(&self, _: &str, imgs: &[String]) -> Result<Vec<f32>> { *self.0.lock().unwrap() += imgs.len(); Ok(vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]) }
        fn embed_multimodal_query(&self, _: &str, imgs: &[String]) -> Result<Vec<f32>> { *self.0.lock().unwrap() += imgs.len(); Ok(vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]) }
    }
    let img_calls = Arc::new(std::sync::Mutex::new(0usize));
    let sock = tmp.path().join("ragd_mm.sock");
    let sock_bg = sock.clone();
    let calls_bg = Arc::clone(&img_calls);
    let ragd_t = std::thread::spawn(move || serve_embedder_on_socket(&sock_bg, &MmSpyEmbedder(calls_bg), Duration::from_secs(5)));
    for _ in 0..40 { if sock.exists() { break; } std::thread::sleep(Duration::from_millis(20)); }
    let shared_emb = SharedEmbedder::for_socket(sock.clone(), 8);
    let mut store = RagStore::open_in_memory(8)?;
    store.add_message_multimodal(&shared_emb, "p", "c", "Hero card layout", "PASS", "Crisp Linear spacing", "judge", std::slice::from_ref(&k1), std::slice::from_ref(&b64))?;
    let hits = store.search_multimodal(&shared_emb, "Hero card", std::slice::from_ref(&b64), 3)?;
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].example.media_paths, vec![k1.clone()], "media_paths must persist in SQLite media_json");
    assert!(*img_calls.lock().unwrap() >= 2, "multimodal doc + query must traverse ragd UDS RPC");

    let seen_clone_imgs = Arc::new(std::sync::Mutex::new(Vec::<Vec<String>>::new()));
    struct VisualSpyClone(Arc<std::sync::Mutex<Vec<Vec<String>>>>);
    #[async_trait::async_trait]
    impl CloneBackend for VisualSpyClone {
        async fn predict(&self, _: &str, _: &str) -> Result<String> { Ok("PASS: ok".into()) }
        async fn predict_multimodal(&self, _: &str, _: &str, imgs: &[String]) -> Result<String> {
            self.0.lock().unwrap().push(imgs.to_vec());
            Ok("PASS: matches approved screenshot".into())
        }
    }
    let judge = CloneJudge::new(store, shared_emb, VisualSpyClone(Arc::clone(&seen_clone_imgs)), "Minimal UI", 0.65).with_media_root(data_dir);
    let out_jpg = serde_json::json!({"screenshot": data_dir.join(&k_jpg).display().to_string()});
    // Low-stake: unified RAG + visual precedent recall (2 images: precedent PNG + current JPG), never escalates!
    assert!(matches!(judge.judge("Hero card", "", &out_jpg, false).await?, ConfidenceDecision::LowStakeVerdict { passed: true, .. }));
    assert!(matches!(judge.judge("Hero card", "", &out_jpg, true).await?, ConfidenceDecision::TrustedVerdict { passed: true, .. }));
    let calls_imgs = seen_clone_imgs.lock().unwrap();
    assert_eq!(calls_imgs[0].len(), 2, "low-stake must attach precedent image + deliverable image");
    assert_eq!(calls_imgs[1].len(), 2, "high-stake must attach precedent image + deliverable image");
    assert!(SharedEmbedder::shutdown_socket(&sock));
    let _ = ragd_t.join();

    // 4) QLoRA multimodal JSONL record detected as vision dataset by clone/train_clone.py
    let jsonl = tmp.path().join("clone_training.jsonl");
    record_escalation_verdict_with_media(None, &jsonl, "p", "c", "Hero card layout", true, "Crisp spacing", std::slice::from_ref(&k1))?;
    let line = fs::read_to_string(&jsonl)?;
    let rec: Value = serde_json::from_str(line.trim())?;
    let parts = rec["messages"][1]["content"].as_array().expect("multimodal content array");
    assert_eq!(parts[0]["type"], "image_url");
    assert_eq!(parts[1]["type"], "text");
    let py_check = Command::new("python3")
        .args(["-c", &format!("import sys; sys.path.insert(0, 'clone'); import train_clone; recs = train_clone.load_jsonl_messages(train_clone.Path({:?})); assert train_clone.has_vision_records(recs)", jsonl.to_str().unwrap())])
        .output()?;
    assert!(py_check.status.success(), "train_clone.has_vision_records failed: {}", String::from_utf8_lossy(&py_check.stderr));
    Ok(())
}

#[test]
fn single_embedder_hardware_mismatch_policy_nomic_fusion_and_rag_reindex() -> Result<()> {
    use mochi::embedder::fuse_normalized_vectors;
    use mochi::embedder_policy::{
        EmbedderBackend, EmbedderManifest, detect_hardware_mismatch_for, is_embedder_installed,
    };
    use mochi::media::{resolve_media_to_base64, store_image_bytes};
    use mochi::rag::RagStore;
    use mochi::vl_embedder::{QWEN3_VL_GGUF_FILE, QWEN3_VL_MMPROJ_FILE};

    // 1) Hardware mismatch matrix: ALWAYS triggers when mismatched (never suppressed!)
    let up_ready = detect_hardware_mismatch_for(EmbedderBackend::NomicVlV15, true, true).expect("CPU->GPU must prompt");
    assert_eq!(up_ready.recommended, EmbedderBackend::Qwen3Vl2b);
    assert!(up_ready.llama_server_ready);
    assert!(up_ready.message.contains("Replace with Qwen3-VL-Embedding-2B"));

    let up_no_bin = detect_hardware_mismatch_for(EmbedderBackend::NomicVlV15, true, false).expect("CPU->GPU without llama-server still notifies");
    assert!(!up_no_bin.llama_server_ready);
    assert!(up_no_bin.message.contains("llama-server"));

    let down = detect_hardware_mismatch_for(EmbedderBackend::Qwen3Vl2b, false, true).expect("GPU->CPU must prompt");
    assert_eq!(down.recommended, EmbedderBackend::NomicVlV15);
    assert!(detect_hardware_mismatch_for(EmbedderBackend::Qwen3Vl2b, true, true).is_none());
    assert!(detect_hardware_mismatch_for(EmbedderBackend::NomicVlV15, false, false).is_none());

    // 2) Single-embedder manifest + wipe invariant (no two embedders coexist on disk)
    let tmp = tempdir()?;
    let mdir = tmp.path().join("models");
    fs::create_dir_all(mdir.join("nomic"))?;
    fs::write(mdir.join("nomic/model_quantized.onnx"), b"onnx")?;
    EmbedderManifest { backend: EmbedderBackend::NomicVlV15, dim: 256 }.save(&mdir)?;
    assert!(is_embedder_installed(&mdir));

    fs::remove_dir_all(&mdir)?;
    fs::create_dir_all(&mdir)?;
    assert!(!is_embedder_installed(&mdir), "wiping models dir must remove previous embedder completely");
    fs::write(mdir.join(QWEN3_VL_GGUF_FILE), b"gguf")?;
    fs::write(mdir.join(QWEN3_VL_MMPROJ_FILE), b"mmproj")?;
    EmbedderManifest { backend: EmbedderBackend::Qwen3Vl2b, dim: 256 }.save(&mdir)?;
    assert!(is_embedder_installed(&mdir));
    assert!(!mdir.join("nomic").exists(), "old CPU embedder files must be completely gone");

    // 3) Matryoshka truncation + aligned joint text+image fusion yields unit-length vector
    let fused = fuse_normalized_vectors(&[vec![3.0, 0.0, 0.0, 99.0], vec![0.0, 4.0, 0.0, -99.0]], 3)?;
    assert_eq!(fused.len(), 3);
    let norm: f32 = fused.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-5);
    assert!((fused[0] - fused[1]).abs() < 1e-5, "equal-weight normalized text+image fusion");

    // 4) Switching embedder re-indexes ALL rows (including persisted media screenshots) into the new vector space!
    struct AxisEmbedder(usize, Arc<std::sync::Mutex<usize>>);
    impl Embedder for AxisEmbedder {
        fn dim(&self) -> usize { 8 }
        fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            Ok(texts.iter().map(|_| { let mut v = vec![0.0; 8]; v[self.0] = 1.0; v }).collect())
        }
        fn embed_multimodal_document(&self, _: &str, imgs: &[String]) -> Result<Vec<f32>> {
            *self.1.lock().unwrap() += imgs.len();
            let mut v = vec![0.0; 8]; v[self.0] = 1.0; Ok(v)
        }
        fn embed_multimodal_query(&self, _: &str, imgs: &[String]) -> Result<Vec<f32>> {
            *self.1.lock().unwrap() += imgs.len();
            let mut v = vec![0.0; 8]; v[self.0] = 1.0; Ok(v)
        }
    }
    let data_dir = tmp.path().join("data");
    let png = [0x89u8, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 7, 7];
    let media_key = store_image_bytes(&data_dir, &png, Some("png"))?;
    let b64 = resolve_media_to_base64(&data_dir, &media_key).unwrap();
    let old_emb = AxisEmbedder(0, Arc::new(std::sync::Mutex::new(0)));
    let new_img_count = Arc::new(std::sync::Mutex::new(0usize));
    let new_emb = AxisEmbedder(3, Arc::clone(&new_img_count));

    let mut store = RagStore::open(data_dir.join("rag.db"), 8)?;
    store.add_message_multimodal(&old_emb, "p", "c", "Card layout", "PASS", "Airy", "judge", std::slice::from_ref(&media_key), std::slice::from_ref(&b64))?;
    store.compact_index()?;
    // Before re-index: orthogonal new embedder sees ~0 similarity!
    let before = store.search_multimodal(&new_emb, "unrelated", std::slice::from_ref(&b64), 1)?;
    assert!(before[0].similarity < 0.05, "old vector space must be orthogonal to new embedder");

    // Re-index with new embedder: MUST re-embed persisted media + text and achieve ~1.0 similarity!
    let count = store.reindex_all(&new_emb, &data_dir)?;
    assert_eq!(count, 1);
    assert!(*new_img_count.lock().unwrap() >= 2, "reindex_all must pass persisted image bytes to new multimodal embedder");
    let after = store.search_multimodal(&new_emb, "unrelated", std::slice::from_ref(&b64), 1)?;
    assert!(after[0].similarity > 0.99, "reindexed vector must match new embedder space (got {})", after[0].similarity);
    assert_eq!(after[0].example.media_paths, vec![media_key]);
    Ok(())
}

#[tokio::test]
async fn pillar1_http_retry_sse_truncation_and_upstream_400_invariants() -> Result<()> {
    use mochi::http_retry::{is_json_payload_too_large, parse_retry_after_secs};

    // 1) Structured 413 detection vs numeric false-positive ("request 41392 bytes").
    assert!(is_json_payload_too_large(r#"{"error":{"code":413,"message":"too large"}}"#));
    assert!(is_json_payload_too_large(r#"{"error":{"message":"All failed (last: aisense 413: {\"error\":\"Model request exceeds 8192 bytes.\"})"}}"#));
    assert!(!is_json_payload_too_large(r#"{"error":{"message":"request 41392 exceeded 500 bytes retry later"}}"#));
    assert_eq!(parse_retry_after_secs("45"), Some(45));
    assert_eq!(parse_retry_after_secs("120"), Some(65));
    // UiError must not false-match "500 tokens" or "404 items".
    assert_eq!(UiError::from_raw("Prompt exceeded 500 tokens budget").badge, "ERROR");
    assert_eq!(UiError::from_raw("OpenRouter HTTP 502 Bad Gateway").badge, "UPSTREAM");
    assert_eq!(UiError::from_raw("OpenRouter HTTP 408 Request Timeout").badge, "TIMEOUT");

    // 2) HTTP 400 mentioning "upstream" must NOT disable streaming or retry!
    let (base400, _, hits400) = spawn_scripted_http(vec![
        ("400 Bad Request", "", r#"{"error":{"message":"upstream provider rejected prompt"}}"#.into()),
        ("200 OK", "", r#"{"output":[]}"#.into()),
    ]).await;
    let client = ProviderClient::with_endpoint("sk-test", format!("{base400}/v1/responses"));
    let input = [ResponseItem::user("hi")];
    let err = client.respond(ResponseRequest::new("test/model", &input)).await.unwrap_err();
    assert_eq!(hits400.load(Ordering::SeqCst), 1, "'upstream' must NEVER trigger stream fallback retry");
    assert!(err.to_string().contains("upstream"), "err={err}");

    // 3) Truncated SSE stream without [DONE] or finish_reason must fail (not fabricate "stop") AND must NOT retry after emitting deltas!
    let sse_trunc = "data: {\"choices\":[{\"delta\":{\"content\":\"half \"}}]}\n\n".to_string();
    let (base_sse, _, hits_sse) = spawn_scripted_http(vec![
        ("200 OK", "Content-Type: text/event-stream\r\n", sse_trunc),
        ("200 OK", "Content-Type: text/event-stream\r\n", "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".into()),
    ]).await;
    let chat_client = ProviderClient::with_endpoint("sk-free", format!("{base_sse}/v1/chat/completions")).with_provider_label("FreeLLMApi");
    let streamed = Arc::new(std::sync::Mutex::new(String::new()));
    let s_clone = Arc::clone(&streamed);
    let err_sse = chat_client.respond(
        ResponseRequest::new("auto", &input).with_on_text_delta(Arc::new(move |d| s_clone.lock().unwrap().push_str(d))),
    ).await.unwrap_err();
    assert_eq!(hits_sse.load(Ordering::SeqCst), 1, "must NOT retry once text deltas were already streamed");
    assert_eq!(streamed.lock().unwrap().as_str(), "half ");
    assert!(err_sse.to_string().contains("without a completed response"), "err={err_sse}");

    // 4) FreeLLMApi Decisions 401/500 must fail closed (NEVER downgrade to Ok(None) via prose!).
    let (base_dec, _, _) = spawn_scripted_http(vec![
        ("401 Unauthorized", "", r#"{"error":{"message":"no enabled key"}}"#.into()),
    ]).await;
    let dec_client = ProviderClient::with_endpoint("sk-free", format!("{base_dec}/v1/chat/completions"))
        .with_provider_label("FreeLLMApi")
        .with_decisions_endpoint(format!("{base_dec}/v1/decisions"));
    let q = [mochi::llm::DecisionChoice { id: "q1", instructions: "ok?", pass_label: "pass", pass_criteria: "yes", fail_label: "fail", fail_criteria: "no" }];
    assert!(dec_client.decide_batch("auto", json!({"x": 1}), &q, None).await.is_err(), "HTTP 401 must NEVER downgrade to Ok(None)");

    // 5) Explicit Retry-After header must NEVER subtract jitter (additive floor only), and prior 502s must NOT steal 429 retry budget.
    for secs in [1u64, 10, 60] {
        let floor = std::time::Duration::from_secs(secs);
        for _ in 0..50 {
            let s = mochi::http_retry::compute_retry_sleep(floor, true);
            assert!(s >= floor + std::time::Duration::from_millis(500), "Retry-After sleep {s:?} fell below floor {floor:?}+500ms");
            assert!(s <= floor + std::time::Duration::from_millis(2500), "Retry-After sleep {s:?} exceeded floor {floor:?}+2500ms");
        }
    }
    let (base_rl, _, hits_rl) = spawn_scripted_http(vec![
        ("502 Bad Gateway", "", r#"{"error":{"message":"transient 502 #1"}}"#.into()),
        ("502 Bad Gateway", "", r#"{"error":{"message":"transient 502 #2"}}"#.into()),
        ("429 Too Many Requests", "Retry-After: 1\r\n", r#"{"error":{"message":"paused 1s"}}"#.into()),
        ("200 OK", "", r#"{"ok":true}"#.into()),
    ]).await;
    let http = reqwest::Client::new();
    let t0 = std::time::Instant::now();
    let resp = mochi::http_retry::send_with_retries(
        || http.get(format!("{base_rl}/rl")),
        "rl-test",
        &mochi::http_retry::RETRY_BACKOFFS_SECS,
    ).await?;
    let elapsed = t0.elapsed();
    assert_eq!(resp.status().as_u16(), 200);
    assert_eq!(hits_rl.load(Ordering::SeqCst), 4);
    assert!(elapsed >= std::time::Duration::from_millis(1500), "502+429(Retry-After:1) slept too briefly: {elapsed:?}");
    Ok(())
}

#[tokio::test]
async fn resource_meter_self_calibrates_and_merged_interval_local_overhead_accounts_parallel_calls() -> Result<()> {
    use mochi::llm::ResourceMeter;
    use mochi::system_log::SystemLogLlmClient;
    use std::time::Duration;

    // 1. Self-calibrating ResourceMeter:
    //    (a) Turn-1 small raw prompt (<4k) updates context_tokens immediately and must NOT wildly skew token_scale.
    let mut meter = ResourceMeter::new(20, 100_000);
    meter.record_api_usage(1_000, 3_500);
    assert_eq!(meter.context_tokens, 3_500, "record_api_usage must update context_tokens immediately");
    assert_eq!(meter.scale_tokens(10_000), 10_000, "small Turn-1 prompt must not distort token_scale");
    meter.apply_transcript_estimate(1_200, 1, 200);
    assert_eq!(meter.context_tokens, 3_700, "anchor must track actual provider tokens + scaled delta");

    //    (b) Dense numeric/JSON transcript calibrates via marginal delta:
    //        (31_000 - 3_500) / (20_000 - 1_000) = 27_500 / 19_000 ~= 1.4474 (canceling fixed tool-schema overhead).
    meter.record_api_usage(20_000, 31_000);
    assert_eq!(meter.context_tokens, 31_000, "record_api_usage must immediately reflect observed actual_input_tokens");
    assert!((meter.scale_tokens(10_000) as isize - 14_474).abs() <= 50, "expected ~1.447x marginal calibration, got {}", meter.scale_tokens(10_000));
    meter.apply_transcript_estimate(24_000, 2, 4_000);
    assert!((meter.context_tokens as isize - 36_789).abs() <= 100, "anchor + calibrated delta: got {}", meter.context_tokens);
    assert!((meter.live_output_tokens as isize - 5_789).abs() <= 50, "live outputs scaled too: got {}", meter.live_output_tokens);

    //    (c) After self_prune shrinks raw_total below anchor_raw, meter preserves api_anchor and subtracts scaled delta
    //        (31_000 - 10_000 * 1.4474 ~= 16_526), retaining fixed instructions/tools overhead!
    meter.apply_transcript_estimate(10_000, 1, 1_000);
    assert!((meter.context_tokens as isize - 16_526).abs() <= 100, "post-prune context must preserve anchor & subtract scaled delta: {}", meter.context_tokens);

    //    (d) Fresh meter first-sample fallback (>=4k raw) + lower clamp at 0.5x.
    let mut fresh = ResourceMeter::new(10, 100_000);
    fresh.record_api_usage(20_000, 31_000);
    assert!((fresh.scale_tokens(10_000) as isize - 15_500).abs() <= 50, "first large sample uses full ratio");
    let mut low = ResourceMeter::new(10, 100_000);
    low.record_api_usage(10_000, 2_000);
    assert_eq!(low.scale_tokens(10_000), 5_000, "token_scale must clamp at 0.5 floor");

    // 2. Merged-interval `local_overhead_ms` on concurrent parallel LLM calls:
    //    2 overlapping 110ms calls staggered by 30ms (~140ms merged API union) + 90ms local work (~230ms total wall)
    //    => sum(llm_wait_ms) >= 200ms, yet `local_overhead_ms` MUST be > 30ms (never clamped to 0 by raw sum subtraction!).
    struct SlowLlm;
    #[async_trait]
    impl LlmClient for SlowLlm {
        async fn respond(&self, req: ResponseRequest<'_>) -> Result<ModelResponse> {
            tokio::time::sleep(Duration::from_millis(110)).await;
            Ok(ModelResponse {
                model: req.model.into(),
                output: vec![ResponseItem::assistant("ok")],
                input_tokens: 100,
                output_tokens: 10,
                ..Default::default()
            })
        }
    }
    let started = std::time::Instant::now();
    let logged = Arc::new(SystemLogLlmClient::new(Arc::new(SlowLlm)));
    let input = vec![ResponseItem::user("hi")];
    let c1 = Arc::clone(&logged);
    let i1 = input.clone();
    let t1 = tokio::spawn(async move { c1.respond(ResponseRequest::new("m", &i1)).await });
    tokio::time::sleep(Duration::from_millis(30)).await;
    let c2 = Arc::clone(&logged);
    let i2 = input.clone();
    let t2 = tokio::spawn(async move { c2.respond(ResponseRequest::new("m", &i2)).await });
    t1.await??;
    t2.await??;
    // Simulate 90ms of purely local work with 0 active API calls.
    tokio::time::sleep(Duration::from_millis(90)).await;

    let summary = logged.build_summary("done".into(), "m".into(), 1, 0, 0, 0, started, 0, 0, std::path::Path::new("/tmp/tx"));
    assert!(summary.timings.llm_wait_ms >= 200, "cumulative llm_wait_ms should sum both calls: {:?}", summary.timings);
    assert!(
        summary.timings.local_overhead_ms >= 30,
        "merged-interval local_overhead_ms must NOT clamp to 0 under parallel LLM calls: {:?}",
        summary.timings
    );
    assert!(
        summary.timings.local_overhead_ms < summary.timings.wall_ms,
        "local_overhead_ms must stay strictly below wall_ms: {:?}",
        summary.timings
    );
    Ok(())
}

#[test]
fn compact_json_state_never_drops_proposed_keys_when_user_messages_huge() {
    use mochi::llm::compact_json_state_to_bytes;

    // 1) Huge 20 KB user_messages + proposed_command + metadata must shrink user_messages <= 50% budget
    //    and NEVER drop proposed_* keys or pulverize proposed_command!
    let huge_prompt = format!("START_REQUIREMENT {} END_REQUIREMENT", "verbose_user_spec ".repeat(1_200));
    let state = json!({
        "user_messages": huge_prompt,
        "proposed_command": {
            "command": "cargo test --test integration -- --nocapture",
            "reason": "verify integration suite passes cleanly"
        },
        "auxiliary_notes": "note ".repeat(400)
    });
    let out = compact_json_state_to_bytes(&state, 4_200);
    let total_bytes = serde_json::to_vec(&out).unwrap().len();
    assert!(total_bytes <= 4_200, "must fit budget, got {total_bytes}");
    assert!(out.get("proposed_command").is_some(), "proposed_* key must NEVER be deleted");
    assert_eq!(
        out["proposed_command"]["command"].as_str(),
        Some("cargo test --test integration -- --nocapture"),
        "proposed_command must stay intact when user_messages is capped first"
    );
    let um_len = serde_json::to_vec(&out["user_messages"]).unwrap().len();
    assert!(um_len <= 2_100, "oversized user_messages must cap <= max_bytes/2, got {um_len}");

    // 2) Even under extreme budget with >300 leaves, proposed_* stays present and Phase 1 does not stall at 256.
    let mut many = serde_json::Map::new();
    for i in 0..320 {
        many.insert(format!("k{i:03}"), json!(format!("entry {i} with padding text to exceed 120 bytes threshold easily {}", "p".repeat(120))));
    }
    let big_proposed = json!({
        "user_messages": "u".repeat(12_000),
        "proposed_plan": { "items": many },
        "extra_blob": "e".repeat(3_000)
    });
    let out2 = compact_json_state_to_bytes(&big_proposed, 6_000);
    assert!(serde_json::to_vec(&out2).unwrap().len() <= 6_000);
    assert!(out2.get("proposed_plan").is_some(), "proposed_plan must never be dropped");
}

#[tokio::test]
async fn sse_and_wire_null_safety_chat_assembly_emitted_delta_and_stream_options_fallback() -> Result<()> {
    use mochi::llm::{compact_cache_key, is_retryable_embedded_error};

    // 1) Header hygiene: non-ASCII or whitespace session_ids must hash to printable ASCII tokens.
    let bad_sid = "mochi:プロジェクト 1:conv\r\n:exec:main";
    let hashed = compact_cache_key(bad_sid);
    assert!(hashed.starts_with("mochi-") && hashed.bytes().all(|b| (0x21..=0x7E).contains(&b)));

    // 2) is_retryable_embedded_error fails closed unless explicitly retryable.
    assert!(!is_retryable_embedded_error(&json!({"message": "Invalid API key"})));
    assert!(!is_retryable_embedded_error(&json!({"code": 400, "message": "bad request"})));
    assert!(!is_retryable_embedded_error(&json!({"code": 401, "message": "unauthorized"})));
    assert!(is_retryable_embedded_error(&json!({"code": 429, "message": "rate limit"})));
    assert!(is_retryable_embedded_error(&json!({"status": "503", "message": "unavailable"})));
    assert!(is_retryable_embedded_error(&json!({"type": "rate_limit_exceeded"})));
    assert!(is_retryable_embedded_error(&json!({"type": "overloaded"})));

    // 3) Responses API: serde null fields, call_id: null -> id / call_{idx}, non-SSE JSON > 240B over text/event-stream,
    //    and status: "failed" without error failing closed.
    let padding = "z".repeat(320);
    let responses_null_json = json!({
        "model": "test/m",
        "status": "completed",
        "output": [
            {"type": "function_call", "call_id": null, "id": "fc_real", "name": "bash", "arguments": {"cmd": "ls"}},
            {"type": "function_call", "call_id": "", "id": null, "name": "plan", "arguments": null},
            {"type": "message", "role": "assistant", "content": format!("ok-{padding}")}
        ],
        "usage": {
            "input_tokens": null,
            "output_tokens": null,
            "input_tokens_details": {"cached_tokens": null},
            "output_tokens_details": {"reasoning_tokens": null}
        }
    }).to_string();
    assert!(responses_null_json.len() > 400);
    let responses_output_null = json!({
        "model": "test/m",
        "status": "completed",
        "output": null,
        "usage": {"input_tokens": 5, "output_tokens": 0}
    }).to_string();
    let responses_failed_no_err = json!({
        "model": "test/m",
        "status": "failed",
        "output": []
    }).to_string();
    let (base_r, _, hits_r) = spawn_scripted_http(vec![
        ("200 OK", "Content-Type: text/event-stream\r\n", responses_null_json),
        ("200 OK", "", responses_output_null),
        ("200 OK", "", responses_failed_no_err),
    ]).await;
    let r_client = ProviderClient::with_endpoint("sk-test", format!("{base_r}/v1/responses"));
    let input = [ResponseItem::user("hi")];
    let r1 = r_client.respond(ResponseRequest::new("test/m", &input).with_session_id(bad_sid)).await?;
    let fcs = r1.function_calls();
    assert_eq!(fcs.len(), 2);
    assert_eq!(fcs[0].0, "fc_real", "null call_id must fall back to non-empty id");
    assert_eq!(fcs[1].0, "call_1", "empty/null call_id+id must fall back to call_{{idx}}");
    assert!(r1.output_text().contains(&padding), "full >240B non-SSE JSON over text/event-stream must not truncate");

    let r2 = r_client.respond(ResponseRequest::new("test/m", &input)).await?;
    assert!(r2.output.is_empty(), "output: null must deserialize cleanly to empty Vec");

    let r3_err = r_client.respond(ResponseRequest::new("test/m", &input)).await.unwrap_err();
    assert!(r3_err.to_string().contains("failed"), "status=failed without error must fail closed: {r3_err}");
    assert_eq!(hits_r.load(Ordering::SeqCst), 3, "status=failed without retryable code must not retry");

    // 4) Chat Completions SSE:
    //    - stream_options sent and downgraded on 400 WITHOUT disabling stream:true!
    //    - on_delta == None retries after truncated SSE, finish_reason=="error", and empty choices [DONE]!
    //    - missing index across 2 tool calls, repeated name on same id (no "bashbash"), object arguments,
    //      choice.message in SSE, empty finish_reason ignored, and max_tokens -> max_output_tokens!
    let sse_trunc = "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"},\"finish_reason\":\"\"}]}\n\n".to_string();
    let sse_err_fr = "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"error\"}]}\n\ndata: [DONE]\n\n".to_string();
    let sse_empty_done = "data: {\"choices\":[]}\n\ndata: [DONE]\n\n".to_string();
    let sse_complex = concat!(
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"id\":\"c1\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"cmd\\\":\"}}]},\"finish_reason\":\"\"}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"id\":\"c1\",\"function\":{\"name\":\"bash\",\"arguments\":\"\\\"ls\\\"}\"}}]}}]}\n\n",
        "data: {\"choices\":[{\"message\":{\"tool_calls\":[{\"id\":\"c2\",\"function\":{\"name\":\"plan\",\"arguments\":{\"ok\":true}}}]},\"finish_reason\":\"max_tokens\"}]}\n\n",
        "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":null,\"completion_tokens\":12}}\n\n",
        "data: [DONE]\n\n",
    ).to_string();
    let chat_nonstream_nulls = json!({
        "model": "auto",
        "choices": [{
            "message": {
                "content": null,
                "tool_calls": [{
                    "id": null,
                    "function": {"name": "bash", "arguments": {"command": "pwd"}}
                }]
            },
            "finish_reason": "tool_calls"
        }],
        "usage": {"prompt_tokens": null, "completion_tokens": null}
    }).to_string();
    let (base_c, bodies_c, hits_c) = spawn_scripted_http(vec![
        ("400 Bad Request", "", r#"{"error":{"message":"Unknown parameter: stream_options"}}"#.into()),
        ("200 OK", "Content-Type: text/event-stream\r\n", sse_trunc),
        ("200 OK", "Content-Type: text/event-stream\r\n", sse_err_fr),
        ("200 OK", "Content-Type: text/event-stream\r\n", sse_empty_done),
        ("200 OK", "Content-Type: text/event-stream\r\n", sse_complex),
        ("200 OK", "", chat_nonstream_nulls),
    ]).await;
    let c_client = ProviderClient::with_endpoint("sk-free", format!("{base_c}/v1/chat/completions"))
        .with_provider_label("FreeLLMApi");
    let resp = c_client.respond(ResponseRequest::new("auto", &input)).await?;
    assert_eq!(hits_c.load(Ordering::SeqCst), 5, "must downgrade stream_options and retry truncated/error/empty-DONE when on_delta is None");
    {
        let reqs = bodies_c.lock().unwrap();
        let r0: Value = serde_json::from_str(&reqs[0])?;
        let r1_body: Value = serde_json::from_str(&reqs[1])?;
        assert_eq!(r0["stream"], true);
        assert_eq!(r0["stream_options"]["include_usage"], true);
        assert_eq!(r1_body["stream"], true, "stream_options 400 must NOT disable stream:true");
        assert!(r1_body.get("stream_options").is_none());
    }

    let calls = resp.function_calls();
    assert_eq!(calls.len(), 2, "missing index across two distinct ids must not overwrite slot 0: {calls:?}");
    assert_eq!(calls[0], ("c1", "bash", "{\"cmd\":\"ls\"}"), "repeated name on same id must not duplicate");
    assert_eq!(calls[1], ("c2", "plan", "{\"ok\":true}"), "object arguments and choice.message must parse cleanly");
    assert_eq!(resp.incomplete_reason.as_deref(), Some("max_output_tokens"));
    assert_eq!(resp.output_tokens, 12);

    let ns_resp = c_client.respond(ResponseRequest::new("auto", &input)).await?;
    let ns_calls = ns_resp.function_calls();
    assert_eq!(ns_calls, vec![("call_0", "bash", "{\"command\":\"pwd\"}")], "non-streaming Chat null id + object arguments must deserialize cleanly");
    Ok(())
}

#[tokio::test]
async fn config_routing_proxy_4xx_builder_fail_fast_decision_packing_and_cooldown() -> Result<()> {
    use mochi::config::{UserSettings, parse_model_ref};
    use mochi::http_retry::{DECISION_RETRY_BACKOFFS_SECS, extract_provider_message, is_non_retryable_proxy_error, send_with_retries};
    use mochi::llm::DecisionChoice;
    use mochi::provider_chain::ProviderChainClient;

    // 1) parse_model_ref preserves explicit freellmapi/opencode for slash-containing refs.
    assert_eq!(parse_model_ref("aisense/clef", "freellmapi"), ("freellmapi", "aisense/clef"));
    assert_eq!(parse_model_ref("openai/gpt-5", "opencode"), ("opencode", "openai/gpt-5"));
    assert_eq!(parse_model_ref("meta/llama", "openrouter"), ("openrouter", "meta/llama"));
    assert_eq!(parse_model_ref("meta/llama", "unknown"), ("openrouter", "meta/llama"));
    assert_eq!(parse_model_ref("openrouter:aisense/clef", "freellmapi"), ("openrouter", "aisense/clef"));

    // 2) freellmapi_base_url strips all inference path suffixes cleanly.
    for raw in [
        "http://127.0.0.1:31415/v1/responses",
        "http://127.0.0.1:31415/v1/responses/",
        "http://127.0.0.1:31415/v1/chat/completions",
        "http://127.0.0.1:31415/v1/",
    ] {
        let s = UserSettings { freellmapi_url: Some(raw.into()), ..UserSettings::default() };
        assert_eq!(s.freellmapi_base_url(), "http://127.0.0.1:31415", "failed for {raw}");
    }

    // 3) Custom OpenCode endpoint derives custom decisions endpoint.
    let oc_custom = ProviderClient::with_endpoint("oc-k", "https://proxy.opencode.ai/inference/openai/v1/responses");
    assert_eq!(oc_custom.decisions_endpoint(), "https://proxy.opencode.ai/inference/systemone/v1/systemone");
    let oc_local = ProviderClient::with_endpoint("oc-k", "http://127.0.0.1:9999/v1/responses").with_provider_label("OpenCode");
    assert_eq!(oc_local.decisions_endpoint(), "http://127.0.0.1:9999/v1/decisions");

    // 4) ProviderChainClient chooses deterministic default provider when active lacks creds (env-independent).
    let mut s = UserSettings { provider: "unconfigured".into(), ..UserSettings::default() };
    s.set_api_key_for("openrouter", "or-key".into());
    s.set_api_key_for("opencode", "oc-key".into());
    let chain = ProviderChainClient::from_settings(&s, None).expect("chain");
    assert_eq!(chain.provider_name(), "opencode", "must follow deterministic ALL_PROVIDERS order");

    // 5) extract_provider_message across /error/message, /error (str), /message, /detail & proxy-wrapped 4xx fail-fast.
    assert_eq!(extract_provider_message(r#"{"error":{"message":"m1"}}"#), "m1");
    assert_eq!(extract_provider_message(r#"{"error":"m2"}"#), "m2");
    assert_eq!(extract_provider_message(r#"{"message":"m3"}"#), "m3");
    assert_eq!(extract_provider_message(r#"{"detail":"m4"}"#), "m4");
    assert!(is_non_retryable_proxy_error(r#"{"error":{"message":"upstream HTTP 401 Unauthorized"}}"#));
    assert!(is_non_retryable_proxy_error(r#"{"detail":"provider 422: invalid schema"}"#));
    assert!(is_non_retryable_proxy_error(r#"{"error":"backend status=403 forbidden"}"#));
    assert!(!is_non_retryable_proxy_error(r#"{"error":{"message":"processed 404 items retry later"}}"#));
    assert!(!is_non_retryable_proxy_error(r#"{"error":{"message":"transient upstream 502: gateway down"}}"#));

    // 6) send_with_retries fails immediately on reqwest builder errors (1 attempt, 0 retries).
    let http = reqwest::Client::new();
    let attempts = AtomicUsize::new(0);
    let err_b = send_with_retries(|| {
        attempts.fetch_add(1, Ordering::SeqCst);
        http.get("http://[invalid-url")
    }, "builder-test", DECISION_RETRY_BACKOFFS_SECS).await.unwrap_err();
    assert_eq!(attempts.load(Ordering::SeqCst), 1, "builder error must NEVER retry: {err_b}");

    // 7) Proxy-wrapped deterministic 401 inside HTTP 502 fails fast in 1 hit (0 retries).
    let (base_p401, _, hits_p401) = spawn_scripted_http(vec![
        ("502 Bad Gateway", "", r#"{"error":"upstream HTTP 401 Unauthorized"}"#.into()),
        ("200 OK", "", r#"{"ok":true}"#.into()),
    ]).await;
    assert!(send_with_retries(|| http.get(format!("{base_p401}/x")), "proxy-401", DECISION_RETRY_BACKOFFS_SECS).await.is_err());
    assert_eq!(hits_p401.load(Ordering::SeqCst), 1, "proxy-wrapped 401 inside 502 must fail fast");

    // 8) Decision packing (3 questions + big state -> 1 HTTP call) & incomplete answer rejection.
    let qs3 = [
        DecisionChoice { id: "q1", instructions: "Check rule 1", pass_label: "pass", pass_criteria: "ok", fail_label: "fail", fail_criteria: "no" },
        DecisionChoice { id: "q2", instructions: "Check rule 2", pass_label: "pass", pass_criteria: "ok", fail_label: "fail", fail_criteria: "no" },
        DecisionChoice { id: "q3", instructions: "Check rule 3", pass_label: "pass", pass_criteria: "ok", fail_label: "fail", fail_criteria: "no" },
    ];
    let ok3 = json!({
        "model": "clef",
        "answers": {
            "q1": {"probabilities": {"pass": 0.9}},
            "q2": {"probabilities": {"pass": 0.8}},
            "q3": {"probabilities": {"pass": 0.7}}
        }
    }).to_string();
    let partial = json!({"model": "clef", "answers": {"q1": {"probabilities": {"pass": 0.9}}}}).to_string();
    let (base_pack, _, hits_pack) = spawn_scripted_http(vec![
        ("200 OK", "", ok3),
        ("200 OK", "", partial),
    ]).await;
    let pack_client = ProviderClient::with_endpoint("fl-k", format!("{base_pack}/v1/responses"))
        .with_provider_label("FreeLLMApi");
    let big_state = json!({"proposed_plan": "a".repeat(10_000)});
    let batch = pack_client.decide_batch("auto", big_state, &qs3, None).await?.expect("batch");
    assert_eq!(batch.scores.len(), 3);
    assert_eq!(hits_pack.load(Ordering::SeqCst), 1, "3 questions must pack into 1 single HTTP request");

    let inc_err = pack_client.decide_batch("auto", json!({"x": 1}), &qs3[..2], None).await.unwrap_err();
    assert!(inc_err.to_string().contains("q2"), "incomplete answer map must list missing id q2: {inc_err}");

    // 9) Decision API outage cooldown: 2 consecutive 502 failures (3 hits each via &[1, 2]) arm 60s cooldown,
    //    so the 3rd call fast-fails in <50ms with 0 HTTP hits!
    let (base_cd, _, hits_cd) = spawn_scripted_http(vec![
        ("502 Bad Gateway", "", r#"{"error":{"message":"gateway down 1"}}"#.into()),
        ("502 Bad Gateway", "", r#"{"error":{"message":"gateway down 2"}}"#.into()),
        ("502 Bad Gateway", "", r#"{"error":{"message":"gateway down 3"}}"#.into()),
        ("502 Bad Gateway", "", r#"{"error":{"message":"gateway down 4"}}"#.into()),
        ("502 Bad Gateway", "", r#"{"error":{"message":"gateway down 5"}}"#.into()),
        ("502 Bad Gateway", "", r#"{"error":{"message":"gateway down 6"}}"#.into()),
        ("200 OK", "", r#"{"answers":{"q1":{"probabilities":{"pass":0.9}}}}"#.into()),
    ]).await;
    let cd_client = ProviderClient::with_endpoint("fl-k", format!("{base_cd}/v1/responses"))
        .with_provider_label("FreeLLMApi");
    assert!(cd_client.decide_batch("auto", json!({"x": 1}), &qs3[..1], None).await.is_err());
    assert_eq!(hits_cd.load(Ordering::SeqCst), 3, "DECISION_RETRY_BACKOFFS_SECS=[1,2] => 3 total attempts");
    assert!(cd_client.decide_batch("auto", json!({"x": 2}), &qs3[..1], None).await.is_err());
    assert_eq!(hits_cd.load(Ordering::SeqCst), 6);
    let t0 = std::time::Instant::now();
    let cd_err = cd_client.decide_batch("auto", json!({"x": 3}), &qs3[..1], None).await.unwrap_err();
    assert!(t0.elapsed() < Duration::from_millis(200), "cooldown must fast-fail immediately");
    assert!(cd_err.to_string().contains("cooldown"), "err={cd_err}");
    assert_eq!(hits_cd.load(Ordering::SeqCst), 6, "cooldown call must send 0 HTTP requests");
    Ok(())
}

#[tokio::test]
async fn system_log_prefix_isolation_monotonic_seq_decider_accounting_and_bounded_readers() -> Result<()> {
    use mochi::llm::DecisionChoice;
    use mochi::system_log::{read_system_log_filtered, summarize_system_log_file};

    struct RoutedFailOnceLlm(AtomicUsize);
    #[async_trait]
    impl LlmClient for RoutedFailOnceLlm {
        async fn respond(&self, req: ResponseRequest<'_>) -> Result<ModelResponse> {
            let k = self.0.fetch_add(1, Ordering::SeqCst);
            if k == 1 { anyhow::bail!("transient failure"); }
            Ok(ModelResponse {
                output: vec![ResponseItem::assistant("ok")],
                input_tokens: 100, output_tokens: 10, model: req.model.into(),
                routed_model: Some("aisense/routed-v1".into()), ..Default::default()
            })
        }
        async fn decide_batch(&self, _m: &str, _s: Value, q: &[DecisionChoice<'_>], _sid: Option<&str>) -> Result<Option<mochi::llm::DecisionBatch>> {
            Ok(Some(mochi::llm::DecisionBatch::from_scores(q.iter().map(|c| (c.id.into(), 0.9)).collect())))
        }
    }

    let tmp = tempdir()?;
    let log_path = tmp.path().join("system.jsonl");
    let sys_log = Arc::new(SystemLog::new(Some(log_path.clone()), None));
    let cli = SystemLogLlmClient::with_shared_and_log(
        Arc::new(RoutedFailOnceLlm(AtomicUsize::new(0))),
        Arc::new(std::sync::Mutex::new(TokenUsageTotals::default())),
        sys_log,
    );

    // 1) Stateless (:tool_guard:, :ext_router:) and session_id: None never pollute prefix stability.
    let i1 = [ResponseItem::user("a")];
    let i2 = [ResponseItem::user("different")];
    cli.respond(ResponseRequest::new("auto", &i1).with_session_id("mochi:p:c:tool_guard:bash")).await?;
    // Call index 1 fails -> must NOT commit to prefix map!
    assert!(cli.respond(ResponseRequest::new("auto", &i1).with_session_id("mochi:p:c:executor:main")).await.is_err());
    // Next call on same executor session is still cold (prefix_stable == None) because failed call didn't commit.
    cli.respond(ResponseRequest::new("auto", &i1).with_session_id("mochi:p:c:executor:main")).await?;
    // Same session with changed model -> prefix_stable == Some(false).
    cli.respond(ResponseRequest::new("other-model", &i1).with_session_id("mochi:p:c:executor:main")).await?;
    // Stateless second call with different input -> still prefix_stable == None (never breaks!).
    cli.respond(ResponseRequest::new("auto", &i2).with_session_id("mochi:p:c:tool_guard:bash")).await?;
    // Anonymous (session_id: None) -> prefix_stable == None.
    cli.respond(ResponseRequest::new("auto", &i2)).await?;
    // Decider call must increment decider_calls ONLY, NOT llm_calls!
    let dq = [DecisionChoice { id: "d1", instructions: "ok?", pass_label: "pass", pass_criteria: "y", fail_label: "fail", fail_criteria: "n" }];
    cli.decide_batch("clef", json!({}), &dq, Some("mochi:p:c:tool_guard:bash")).await?;

    let traces = cli.traces();
    assert_eq!(traces.len(), 7);
    let seqs: Vec<usize> = traces.iter().map(|t| t.call_seq).collect();
    assert_eq!(seqs, vec![1, 2, 3, 4, 5, 6, 7], "call_seq must be strictly monotonic across Err/Ok/decide_batch");
    assert_eq!(traces[0].model, "aisense/routed-v1", "LlmCallTrace must log effective_model (routed_model)");
    assert_eq!(traces[0].prefix_stable, None, "stateless tool_guard must not track prefix");
    assert_eq!(traces[2].prefix_stable, None, "failed call must not commit to prefix map");
    assert_eq!(traces[3].prefix_stable, Some(false), "model change must trip prefix_stable=Some(false)");
    assert_eq!(traces[4].prefix_stable, None, "second stateless tool_guard call must stay None");
    assert_eq!(traces[5].prefix_stable, None, "session_id=None must stay None");

    let snap = cli.snapshot();
    assert_eq!(snap.llm_calls, 5, "llm_calls must count ONLY successful respond calls (not decide_batch)");
    assert_eq!(snap.decider_calls, 1);
    assert_eq!(snap.failed_calls, 1);

    // 2) Bounded log readers: keep valid final line without trailing '\n' and skip >2 MiB lines without OOM.
    let edge_log = tmp.path().join("edge.jsonl");
    let mut raw = fs::read(&log_path)?;
    // Append an oversized 2.5 MiB corrupt line followed by a valid final line WITHOUT trailing '\n'.
    raw.extend_from_slice(b"{\"seq\":999,\"junk\":\"");
    raw.extend(std::iter::repeat_n(b'x', 2 * 1024 * 1024 + 262_144));
    raw.extend_from_slice(b"\"}\n");
    let final_ev = json!({
        "seq": 1000, "ts_ms": 1, "ts": "2026-01-01T00:00:00Z", "uptime_ms": 1,
        "event": "startup", "mode": "test", "version": "0.1", "workspace": "/tmp",
        "init_ms": 42, "settings_ms": 1, "git_init_ms": 1
    }).to_string();
    raw.extend_from_slice(final_ev.as_bytes()); // intentionally NO trailing '\n'!
    fs::write(&edge_log, raw)?;

    let evs = read_system_log_filtered(&edge_log, Some("startup"), None, None)?;
    assert_eq!(evs.len(), 1, "read_system_log_filtered must keep final line without '\\n' after over-cap line");
    let agg = summarize_system_log_file(&edge_log, None, None)?;
    assert_eq!(agg["startup_ms"].as_u64(), Some(42), "summarize_system_log_file must keep final line without '\\n'");
    assert_eq!(agg["llm_calls"].as_u64(), Some(6), "5 ok + 1 failed LlmCall events in file");
    assert_eq!(agg["decider_calls"].as_u64(), Some(1));
    Ok(())
}

#[tokio::test]
async fn tools_only_workers_send_required_choice_and_never_poison_transcript_with_dead_text() -> Result<()> {
    use mochi::llm::{MockLlmClient, ResponseItem, ToolChoice};

    let tmp = tempdir()?;
    let cfg = MochiConfig::for_workspace(tmp.path());
    let spec = ProbeSpec { name: "p".into(), summary: None, context: None, spec_code: String::new(), probe_dir: None, probe_source_path: None, probe_binary: None, probe_source_hash: None, constraints: vec![], requests: vec![] };
    let p1 = ResponseItem::function_call("p1", "plan", mochi::protocol::sample_plan_json(false, &[]));
    let p2 = ResponseItem::function_call("p2", "plan", mochi::protocol::sample_plan_json(true, &[]));
    let llm = MockLlmClient::new([
        // Simulate a model that ignores tool_choice="required" and emits dead preamble narration on Turn 1.
        vec![ResponseItem::assistant("DEAD_PREAMBLE_TEXT: Writing the fix now:")],
        vec![p1, ResponseItem::function_call("b1", "bash", r#"{"command":"echo ok > out.txt","timeout_sec":5,"reason":"create out.txt"}"#)],
        vec![p2, ResponseItem::function_call("d1", "done", r#"{"summary":"created out.txt cleanly","reason":"deliverable written"}"#)],
    ]);
    let mut exec = ExecutorLoop::new(&cfg, &llm, vec![spec], None, &NoopSpec);
    let out = exec.run("create out.txt", &mut |_| {}).await?;
    assert!(matches!(out, ExecutorOutcome::Done { .. }), "expected Done, got {out:?}");

    let calls = llm.recorded_calls();
    assert_eq!(calls.len(), 3, "expected 1 dead text turn + 2 tool turns");
    for (i, c) in calls.iter().enumerate() {
        assert_eq!(c.tool_choice, Some(ToolChoice::Required), "Executor turn {i} must request ToolChoice::Required when no async work is pending");
    }
    // Critical anti-priming invariant: Turn 2 & Turn 3 input MUST NOT contain the dead preamble assistant text!
    let turn2_serialized = serde_json::to_string(&calls[1].input)?;
    assert!(!turn2_serialized.contains("DEAD_PREAMBLE_TEXT"), "dead no-tool preamble must not pollute transcript history: {turn2_serialized}");
    assert!(turn2_serialized.contains("Submit your structured execution plan via `plan` first"), "Turn 2 should still receive the concise Runtime Notice");
    Ok(())
}
