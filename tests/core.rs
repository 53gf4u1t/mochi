mod common;

use anyhow::Result;
use async_trait::async_trait;
use common::BasisEmbedder;
use opentui::input::{KeyCode, Modifiers as KeyModifiers};
use mochi::cache::{CacheEntry, CacheKeyInput, SpecCache, canonicalize_json, compute_hash, normalize_spec_code, now_unix_secs};
use mochi::circuit::{Appeal, AppealResolution, CircuitBreaker, CircuitState, SpecifierAdjudicator};
use mochi::clone::{CloneBackend, CloneJudge, ConfidenceDecision, decide_verdict, extract_image_urls, parse_clone_verdict};
use mochi::clone_data::{dataset_breakdown, record_contradiction_resolution, record_escalation_verdict, record_qa_turn_with_media};
use mochi::config::{DEFAULT_CLONE_MODEL, DEFAULT_DECIDER_MODEL, DEFAULT_EXECUTOR_MODEL, DEFAULT_COMPANION_MODEL, DeciderKind, MochiConfig, UserSettings, load_persona, mask_api_key, save_persona, validate_model_id};
use mochi::embedder::Embedder;
use mochi::ledger::{LivingLedger, Requirement, RequirementStatus};
use mochi::llm::{LlmClient, MockLlmClient, ModelCaps, ProviderClient, ResourceMeter, ResponseItem, ResponseRequest};
use mochi::companion::{ClarifyingQuestion, Companion, UserAnswer};
use mochi::prompts::{executor_system_prompt, extract_json_value, companion_system_prompt, strip_think_tags};
use mochi::rag::RagStore;
use mochi::sandbox::SandboxPolicy;
use mochi::shell::{run_bash_sandboxed, run_bash_sandboxed_ms, snapshot_probe_hashes, truncate_head_tail};
use mochi::probe_hub::ProbeHub;
use mochi::transcript::Transcript;
use mochi::tui_state::{ActiveView, AppState, ChatFocus, UiCommand};
use std::fs;
use std::sync::{Arc, Mutex};
use tempfile::tempdir;

#[test]
fn config_allows_any_openrouter_model_and_rejects_empty() {
    assert!(validate_model_id(DEFAULT_COMPANION_MODEL).is_ok());
    assert!(validate_model_id("anthropic/claude-sonnet-4").is_ok());
    assert!(validate_model_id("openai/gpt-4.1").is_ok());
    assert!(validate_model_id("qwen/qwen3-coder").is_ok());
    assert!(validate_model_id("").is_err());
    assert!(validate_model_id("   ").is_err());
    assert!(validate_model_id("bad model with spaces").is_err());

    let s = UserSettings {
        companion_model: "anthropic/claude-sonnet-4".into(),
        specifier_model: "openai/gpt-4.1".into(),
        executor_model: "qwen/qwen3-coder".into(),
        ..UserSettings::default()
    };
    assert_eq!(s.circuit_breaker_threshold, 5);
    assert!(s.validate().is_ok());
}

#[test]
fn config_global_user_store_and_workspace_isolation() -> Result<()> {
    let ws = tempdir()?;
    let mut cfg = MochiConfig::for_workspace(ws.path());
    assert_eq!(cfg.rag_db_path(), ws.path().join(".mochi/rag.db"));
    assert_eq!(cfg.rag_index_path(), ws.path().join(".mochi/rag.usearch"));

    cfg = cfg.with_global_user_store();
    assert!(cfg.rag_db_path().ends_with("rag.db"));
    assert!(cfg.rag_index_path().ends_with("rag.usearch"));
    assert_eq!(cfg.rag_db_path().parent(), Some(UserSettings::data_dir().as_path()));

    let cfg_path = ws.path().join("cfg.json");
    let persona_path = ws.path().join("PERSONA.md");
    let mut s = UserSettings::default();
    s.set_api_key_for("openrouter", "sk-or-v1-secretkey9876".into());
    s.save_to(&cfg_path)?;
    let loaded = UserSettings::load_from(&cfg_path)?;
    assert_eq!(loaded.api_key_for("openrouter").as_deref(), Some("sk-or-v1-secretkey9876"));
    assert_eq!(mask_api_key("sk-or-v1-secretkey9876"), "sk-or-v1...9876");

    save_persona(&persona_path, "- Minimalist\n- Show trade-offs")?;
    assert!(load_persona(&persona_path).contains("Minimalist"));
    Ok(())
}

#[tokio::test]
async fn llm_resource_meter_tracks_cost_and_client_accepts_paid_models() -> Result<()> {
    let mock = MockLlmClient::new([r#"{"ok":true}"#]);
    let input = [ResponseItem::user("hi")];
    let resp = mock.respond(ResponseRequest::new("anthropic/claude-sonnet-4", &input).with_max_output_tokens(32).with_session_id("sess-1")).await?;
    assert_eq!(resp.model, "anthropic/claude-sonnet-4");
    assert_eq!(mock.recorded_calls().len(), 1);
    assert_eq!(mock.recorded_calls()[0].session_id.as_deref(), Some("sess-1"));

    let client = ProviderClient::new("");
    let err = client.respond(ResponseRequest::new("openai/gpt-4.1", &input).with_max_output_tokens(8)).await.unwrap_err();
    assert!(err.to_string().contains("OPENROUTER_API_KEY is empty"));
    // Dynamic prompt-cache detection from OpenRouter model caps (with runtime 400 auto-downgrade)
    let explicit_caps = ModelCaps { context_length: 200_000, supports_cache_write: true, supports_cache_read: true, supports_tools: true, cache_read_ratio: 0.10 };
    let implicit_caps = ModelCaps { context_length: 1_000_000, supports_cache_write: false, supports_cache_read: true, supports_tools: true, cache_read_ratio: 0.25 };
    let no_cache_caps = ModelCaps { context_length: 128_000, supports_cache_write: false, supports_cache_read: false, supports_tools: true, cache_read_ratio: 0.15 };
    assert!(client.should_send_cache_control("google/gemini-2.5-pro", Some(explicit_caps)));
    assert!(client.should_send_cache_control("qwen/qwen3-coder", Some(explicit_caps)));
    assert!(client.should_send_cache_control("deepseek/deepseek-chat", Some(implicit_caps)));
    assert!(client.should_send_cache_control("nvidia/nemotron-3.5-super-vl:free", Some(no_cache_caps)));
    assert!(!client.should_send_cache_control("paid/no-cache-model", Some(no_cache_caps)));

    // 24h OpenRouter model catalog disk cache round-trip + TTL check
    let tmp = tempdir()?;
    let cache_path = tmp.path().join("openrouter_models.json");
    let mut map = std::collections::HashMap::new();
    map.insert("google/gemini-2.5-pro".to_string(), explicit_caps);
    mochi::models_cache::write_catalog_atomic(&cache_path, &map);
    let loaded = mochi::models_cache::read_fresh_catalog(&cache_path, std::time::Duration::from_secs(60)).expect("fresh cache");
    assert_eq!(loaded["google/gemini-2.5-pro"].context_length, 200_000);
    assert!(mochi::models_cache::read_fresh_catalog(&cache_path, std::time::Duration::ZERO).is_none());

    // Single-instance OS flock guard for continuous QLoRA trainer
    let lock1 = mochi::clone_trainer::try_acquire_trainer_lock(tmp.path()).expect("first lock");
    assert!(mochi::clone_trainer::try_acquire_trainer_lock(tmp.path()).is_none(), "second lock must block");
    drop(lock1);
    assert!(mochi::clone_trainer::try_acquire_trainer_lock(tmp.path()).is_some(), "lock must release on drop");

    // Shared Unix-domain-socket ragd protocol round-trip + clean shutdown
    #[cfg(unix)]
    {
        struct FakeEmb;
        impl Embedder for FakeEmb {
            fn dim(&self) -> usize { 4 }
            fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
                Ok(texts.iter().map(|t| vec![t.len() as f32, 1.0, 0.0, 0.5]).collect())
            }
        }
        let sock = tmp.path().join("ragd.sock");
        let sock_srv = sock.clone();
        let srv = std::thread::spawn(move || {
            mochi::ragd::serve_embedder_on_socket(&sock_srv, &FakeEmb, std::time::Duration::from_secs(5))
        });
        for _ in 0..40 {
            if sock.exists() { break; }
            std::thread::sleep(std::time::Duration::from_millis(15));
        }
        let client_emb = mochi::ragd::SharedEmbedder::for_socket(sock.clone(), 4);
        let vecs = client_emb.embed_batch(&["minimal".into(), "fast".into()])?;
        assert_eq!(vecs, vec![vec![7.0, 1.0, 0.0, 0.5], vec![4.0, 1.0, 0.0, 0.5]]);
        assert!(mochi::ragd::SharedEmbedder::shutdown_socket(&sock));
        srv.join().unwrap()?;
        assert!(!sock.exists(), "ragd must unlink socket on clean shutdown");
    }

    let mut meter = ResourceMeter::new(20, 1_000_000).with_compaction_ratio(0.75);
    meter.turn = 2;
    meter.context_tokens = 4_210;
    meter.add_cost(0.0125);
    assert!(meter.format().contains("Cost $0.0125"));
    assert!(meter.format().contains("4,210/1,000,000"));
    assert!(meter.format().contains("auto-cut @ 750,000"));
    Ok(())
}

#[test]
fn transcript_short_handles_reload_and_lossless_fallback_compaction() -> Result<()> {
    let dir = tempdir()?;
    let path = dir.path().join("t.jsonl");
    let mut t = Transcript::new("SYS", Some(path.clone()))?;
    t.push(ResponseItem::user("investigate streaming bug"))?;
    let meter = ResourceMeter::new(50, 100_000).with_compaction_ratio(0.75);

    t.push(ResponseItem::function_call(
        "call-long-uuid-aaaa-1111",
        "bash",
        r#"{"command":"cat /app/vllm/serving.py","timeout_sec":5}"#,
    ))?;
    let h1 = t.push_tagged_tool_output(
        "call-long-uuid-aaaa-1111",
        "BASH exit=0 (42ms) OUT:\n# SPDX-License-Identifier: Apache-2.0\ndef extract_reasoning_streaming(delta):\n    return delta",
        Some(&meter),
    )?;
    assert_eq!(h1, "c1");

    t.push(ResponseItem::function_call(
        "call-long-uuid-bbbb-2222",
        "bash",
        r#"{"command":"pytest tests/test_stream.py","timeout_sec":10}"#,
    ))?;
    let h2 = t.push_tagged_tool_output(
        "call-long-uuid-bbbb-2222",
        "BASH exit=1 (88ms) OUT:\nFAILED test_split_think_tag: assertion error",
        Some(&meter),
    )?;
    assert_eq!(h2, "c2");

    // Reload from disk: handle map must rebuild cleanly and next handle must be c3.
    let mut reloaded = Transcript::load_or_new("SYS", Some(path.clone()))?;
    reloaded.push(ResponseItem::function_call(
        "call-long-uuid-cccc-3333",
        "bash",
        r#"{"command":"ls","timeout_sec":5}"#,
    ))?;
    let h3 = reloaded.push_tagged_tool_output("call-long-uuid-cccc-3333", "BASH exit=0 OUT: ok", None)?;
    assert_eq!(h3, "c3");

    // Short handle variations (`c1`, `[C2]`, `#c3`) all resolve cleanly to their underlying call_ids.
    assert_eq!(
        reloaded.mark_prunable("call-mark", &["c1".into(), "[C2]".into(), "#c3".into()], Some("verified repro".into())),
        3
    );
    let pruned = reloaded.collect_marked_if_optimal(0.15, 10, true)?.expect("forced prune reclaims marked handles");
    assert!(pruned.tokens_saved > 0);
    assert!(reloaded.input_items().iter().any(|it| it.text().contains("verified repro")));

    // Safety-net fallback compaction must preserve FunctionCall arguments and skip SPDX boilerplate.
    let mut fallback = Transcript::new("SYS", Some(dir.path().join("fb.jsonl")))?;
    fallback.push(ResponseItem::user("goal"))?;
    for i in 0..8 {
        let cid = format!("call-uuid-{i}");
        fallback.push(ResponseItem::function_call(
            &cid,
            "bash",
            format!(r#"{{"command":"cat /app/vllm/file_{i}.py","timeout_sec":5}}"#),
        ))?;
        fallback.push_tagged_tool_output(
            &cid,
            &format!(
                "BASH exit=0 (10ms) OUT:\n# SPDX-License-Identifier: Apache-2.0\nclass Parser{i}:\n    {}",
                "payload ".repeat(120)
            ),
            Some(&meter),
        )?;
    }
    assert!(fallback.emergency_compact(512, 0.5)?);
    let digest = fallback.input_items().iter().find(|it| it.text().contains("Event: Compaction Digest")).expect("auto-cut digest present").text();
    assert!(digest.contains("cat /app/vllm/file_0.py"), "fallback digest must preserve bash command arguments: {digest}");
    assert!(digest.contains("class Parser0"), "fallback digest must skip SPDX noise and keep meaningful output: {digest}");
    assert!(!digest.contains("SPDX-License-Identifier"), "fallback digest should skip SPDX boilerplate: {digest}");
    Ok(())
}

#[test]
fn prompts_and_tool_schemas_are_jargon_free_and_complete() {
    use mochi::prompts::*;
    use mochi::research::research_tools;
    use mochi::skills::format_skills_index_cli;
    use mochi::tools::*;
    use mochi::web_research::{parent_web_research_tools, worker_web_tools};

    let prompts = vec![
        companion_system_prompt("", "/ws", "/cs", "/ps", "/ca", "/ext", "/eph", true, false, Some("/full.jsonl")),
        companion_system_prompt("", "/ws", "/cs", "/ps", "/ca", "/ext", "/eph", true, true, Some("/full.jsonl")),
        specifier_system_prompt("", "/ws", "p", "/probes/p", "/ps", "/cs", "/ca", "/ext", "/eph", true, Some("/full.jsonl")),
        exploiter_system_prompt("/ws", "p", "/probes/p", "/cs", "/ps", "/ext", "/eph", Some("/full.jsonl")),
        executor_system_prompt("", "[]", "/ps", "/cs", "/ca", "/ext", "/eph", true, 5, Some("/full.jsonl")),
        format_skills_index_cli().to_string(),
    ];
    let banned_jargon = ["KV-cache GC", "SpecCache", "B-work", "Decision Gate", "Decision Model", "ProbeRunner", "Available Skills", "FTS5"];
    for text in &prompts {
        for jargon in banned_jargon {
            assert!(!text.contains(jargon), "found banned internal jargon `{jargon}` in prompt: {text}");
        }
    }

    let mut all_tools = Vec::new();
    all_tools.extend(companion_tools(false, true));
    all_tools.extend(specifier_tools());
    all_tools.extend(specifier_adjudicate_tools());
    all_tools.extend(executor_tools());
    all_tools.extend(exploiter_tools());
    all_tools.extend(system_enhancer_tools(true));
    all_tools.extend(research_tools());
    all_tools.extend(parent_web_research_tools(true));
    all_tools.extend(parent_web_research_tools(false));
    all_tools.extend(worker_web_tools());

    for tool in &all_tools {
        for jargon in banned_jargon {
            assert!(!tool.description.contains(jargon), "found banned jargon `{jargon}` in tool `{}`", tool.name);
        }
        if let Some(props) = tool.parameters.get("properties").and_then(|v| v.as_object()) {
            for (k, v) in props {
                let desc = v.get("description").and_then(|d| d.as_str()).unwrap_or("");
                assert!(!desc.trim().is_empty(), "tool `{}` property `{k}` must have a description", tool.name);
                for jargon in banned_jargon {
                    assert!(!desc.contains(jargon), "found banned jargon `{jargon}` in tool `{}` prop `{k}`", tool.name);
                }
            }
        }
    }
}

#[test]
fn ledger_and_cache_canonical_and_in_ram() -> Result<()> {
    let dir = tempdir()?;
    let mut ledger = LivingLedger::new();
    ledger.upsert(Requirement {
        id: "r1".into(), summary: "Streaks".into(), rationale: "Core".into(),
        context: "Minimal".into(), stake: 9, status: RequirementStatus::Pending, probe_name: Some("streaks".into()),
    });
    assert!(ledger.requirements[0].is_high_stake());
    ledger.set_probe_status("streaks", RequirementStatus::Pass);
    assert_eq!(ledger.requirements[0].status, RequirementStatus::Pass);
    ledger.save(dir.path().join("ledger.json"))?;
    assert_eq!(LivingLedger::load(dir.path().join("ledger.json"))?.requirements.len(), 1);

    let j1 = serde_json::json!({"b": 2, "a": {"y": true, "x": 1}});
    let j2 = serde_json::json!({"a": {"x": 1, "y": true}, "b": 2});
    assert_eq!(canonicalize_json(&j1), canonicalize_json(&j2));

    let k1 = compute_hash(&CacheKeyInput {
        probe_code: &normalize_spec_code("assert  ok == true"),
        stdin: &canonicalize_json(&j1), stdout: "ok", metadata: "v1",
    });
    let k2 = compute_hash(&CacheKeyInput {
        probe_code: &normalize_spec_code("assert ok == true"),
        stdin: &canonicalize_json(&j2), stdout: "ok", metadata: "v1",
    });
    assert_eq!(k1, k2);

    let cache_dir = dir.path().join(".spec_cache");
    let cache = SpecCache::open(&cache_dir)?;
    assert!(cache.get("nonexistent_hash")?.is_none());
    cache.put(&CacheEntry { key_hash: k1.clone(), passed: true, summary: "ok".into(), judge_confidence: None, cached_at_unix: now_unix_secs() })?;
    let hit = cache.get(&k1)?.expect("cache hit");
    assert!(hit.passed);
    assert_eq!(cache.count()?, 1);
    // Cold reload from disk + corrupted cache entry deletes corrupt file and returns miss cleanly (A1.5)
    let cold = SpecCache::open(&cache_dir)?;
    assert!(cold.get(&k1)?.expect("disk cache hit").passed);
    let corrupt_path = cold.path_for("corrupt_key");
    std::fs::write(&corrupt_path, b"{not valid json")?;
    assert!(cold.get("corrupt_key")?.is_none(), "corrupt cache entry must be treated as miss");
    assert!(!corrupt_path.exists(), "corrupt cache file must be deleted on read");
    Ok(())
}

#[test]
fn prompts_strip_think_and_format_contracts() -> Result<()> {
    assert_eq!(strip_think_tags("a<think>b</think>c"), "ac");
    let v = extract_json_value("<think>hmm</think>\n```json\n[1,2]\n```")?;
    assert_eq!(v.as_array().map(|a| a.len()), Some(2));
    let orch_p = companion_system_prompt("Linear", ".", ".mochi/cs", ".mochi/ps", ".mochi/ca", ".mochi/ext", ".mochi/eph", true, false, Some(".mochi/comp_full.jsonl"));
    assert!(orch_p.contains("trade-offs") && orch_p.contains("Funnel") && orch_p.contains("Laddering") && orch_p.contains("Saturation"));
    let exec_p = executor_system_prompt("Linear", "[]", ".mochi/sp", ".mochi/csp", ".mochi/a", ".mochi/ext", ".mochi/eph", true, 5, Some(".mochi/exec_full.jsonl"));
    assert!(exec_p.contains(".mochi/exec_full.jsonl") && exec_p.contains("Read-only Probe contracts") && exec_p.contains("mochi probe run") && exec_p.contains("5 consecutive failures"));
    Ok(())
}

struct RecordingClone { seen_prompts: Mutex<Vec<String>> }
#[async_trait]
impl CloneBackend for RecordingClone {
    async fn predict(&self, _sys: &str, user_prompt: &str) -> Result<String> {
        self.seen_prompts.lock().unwrap().push(user_prompt.to_string());
        Ok("I hate Notion bloat and want single-screen Linear minimalism.".into())
    }
}

#[tokio::test]
async fn companion_two_step_clone_personalization_and_multi_turn_history() -> Result<()> {
    let dir = tempdir()?;
    let cfg = MochiConfig::for_workspace(dir.path());
    let llm = Arc::new(MockLlmClient::new([
        ResponseItem::function_call("call_0", "ask_question", r#"{"question":"What parts of Notion feel cluttered for your workflow?","options":["Nested databases","Sidebars"],"multi_select":true,"note_prompt":"Why does Notion slow you down?","reason":"clarify specific clutter pain points before planning"}"#),
        ResponseItem::function_call("call_1", "ask_question", r#"{"question":"I remember you dislike heavy Notion sidebars—should this stay a single clean screen like Linear, or allow collapsible views?","options":["Single clean screen","Collapsible sidebar"],"multi_select":false,"note_prompt":"Why does this layout feel better to you?","reason":"confirm layout structure preference with user"}"#),
        ResponseItem::function_call("call_2", "ask_question", r#"{"question":"How should missed days feel visually?","options":["Subtle gray dot","Rolling consistency %"],"multi_select":false,"note_prompt":"Why does that feel better to you?","reason":"clarify missed-day visual treatment"}"#),
    ]));
    let clone = Arc::new(RecordingClone { seen_prompts: Mutex::new(Vec::new()) });
    let mut orch = Companion::new(cfg.clone(), Arc::clone(&llm) as Arc<dyn LlmClient>, Some(clone.clone()));

    let q = orch.handle_user_message("Clean and minimal, not like Notion", None, None).await?.question.expect("expected question");
    assert!(q.question.contains("Linear"));
    assert!(q.note_prompt.contains("Why"));
    assert!(q.clone_prediction.as_deref().unwrap().contains("Linear"));
    assert_eq!(orch.ask_call_index(), 2);
    // Single-thread Responses API history: [user_msg, function_call(call_0), function_call_output(call_0:clone), function_call(call_1)]
    assert_eq!(orch.history().len(), 4);
    assert!(matches!(&orch.history()[1], ResponseItem::FunctionCall { call_id, name, .. } if call_id == "call_0" && name == "ask_question"));
    assert!(matches!(&orch.history()[2], ResponseItem::FunctionCallOutput { call_id, .. } if call_id == "call_0"));
    assert!(!cfg.ledger_path().exists(), "Companion must NEVER write ledger.json");
    // Verify Call #2 continues Call #1's exact KV-cache-hot prefix + native Responses function_call_output + sticky session_id!
    {
        let calls: Vec<_> = llm.recorded_calls().into_iter().filter(|c| !c.session_id.as_deref().unwrap_or("").contains("intent_tracker")).collect();
        assert_eq!(calls.len(), 2);
        let tnames: Vec<&str> = calls[0].tools.iter().map(|t| t.name.as_str()).collect();
        assert!(tnames.contains(&"ask_question"));
        assert!(tnames.contains(&"ask_project_fact"));
        assert!(tnames.contains(&"commit_probe_plan"));
        assert!(tnames.contains(&"dispatch_direct_executor"));
        assert!(tnames.contains(&"bash"));
        assert!(tnames.contains(&"mark_prunable"));
        assert!(tnames.contains(&"manage_extension"));
        assert!(tnames.contains(&"schedule"));
        assert!(!tnames.contains(&"forward_to_specifier"), "forward_to_specifier must be eradicated");
        assert!(calls[0].tools.iter().all(|t| t.strict == mochi::openai_types::schema_is_openai_strict(&t.parameters)));
        assert_eq!(calls[0].tools.len(), calls[1].tools.len());
        assert!(calls[0].instructions.is_some());
        assert_eq!(calls[0].instructions, calls[1].instructions);
        assert!(calls[0].session_id.is_some());
        assert_eq!(calls[0].session_id, calls[1].session_id);
        let req1 = &calls[0].input;
        let req2 = &calls[1].input;
        assert_eq!(req2.len(), req1.len() + 2);
        for (a, b) in req1.iter().zip(req2.iter()) {
            assert_eq!(a, b, "Call #2 must preserve Call #1's exact Responses KV prefix");
        }
        assert!(matches!(req2.last().unwrap(), ResponseItem::FunctionCallOutput { call_id, output } if call_id == "call_0" && output.contains("[AskQuestion#0]: ")));
    }
    // Step 2: verify Clone received the DRAFTED direct question WITH numbered options (1:1 SFT match)!
    {
        let seen = clone.seen_prompts.lock().unwrap();
        assert_eq!(seen.len(), 1);
        assert!(seen[0].contains("What parts of Notion feel cluttered"));
        assert!(seen[0].contains("[1] Nested databases"));
        assert!(seen[0].contains("[2] Sidebars"));
    }

    let mut store = RagStore::open(cfg.rag_db_path(), BasisEmbedder.dim())?;
    let ans = UserAnswer::from_choice("Single clean screen", Some("Fits my 1-screen focus without switching panes".into()));
    let summary = orch.ingest_user_answer(
        &q, &ans,
        Some((&mut store, &BasisEmbedder)), Some(&cfg.training_jsonl_path()), "habit-tracker", "chat-1",
    ).await?;
    assert!(!cfg.ledger_path().exists(), "Ledger is reconciled when Probes are committed");
    assert_eq!(store.count()?, 1);
    assert_eq!(summary.turn_no, 1);
    assert_eq!(summary.note.as_deref(), Some("Fits my 1-screen focus without switching panes"));
    assert_eq!(DEFAULT_CLONE_MODEL, "mlx-community/Qwen3.5-2B-OptiQ-4bit");

    // Reloading Companion & calling draft_next_question does NOT duplicate user history & preserves turn count
    let mut orch_reloaded = Companion::new(cfg.clone(), Arc::clone(&llm) as Arc<dyn LlmClient>, None);
    assert_eq!(orch_reloaded.history().len(), 5);
    let q2 = orch_reloaded.draft_next_question().await?;
    assert!(q2.question.contains("missed days"));
    assert_eq!(orch_reloaded.history().len(), 6);
    let s2 = orch_reloaded.ingest_user_answer(&q2, &UserAnswer::from_choice("Subtle gray dot", None), None, None, "habit-tracker", "chat-1").await?;
    assert_eq!(s2.turn_no, 2);

    // Dynamic context budget uses OpenRouter model context * ratio, or explicit override
    let mut budget_cfg = cfg.clone();
    budget_cfg.context_budget_ratio = 0.80;
    budget_cfg.context_limit_override = None;
    assert_eq!(budget_cfg.effective_context_budget(Some(200_000)), 160_000);
    budget_cfg.context_limit_override = Some(64_000);
    assert_eq!(budget_cfg.effective_context_budget(Some(200_000)), 64_000);

    // Programmatic LivingLedger reconciliation + strict metadata validation
    let probes_dir = cfg.probes_dir();
    fs::create_dir_all(&probes_dir)?;
    fs::create_dir_all(probes_dir.join("ui_clean/public"))?;
    fs::write(probes_dir.join("ui_clean/probe.rs"), concat!(
        "//! @id: ux-clean\n",
        "//! @summary: Single-screen Linear minimalism\n",
        "//! @rationale: Avoids Notion sidebar clutter\n",
        "//! @context: Main habit dashboard\n",
        "//! @stake: 9\n",
        "fn main() {}\n"
    ))?;
    fs::write(probes_dir.join("ui_clean/public/c1.json"), r#"{"action":"run","payload":{},"expected":{"ok":true}}"#)?;
    let (mut ledger, errs) = mochi::ledger::LivingLedger::reconcile_from_probes_dir(&probes_dir, &mochi::ledger::LivingLedger::new())?;
    assert!(errs.is_empty(), "unexpected validation errors: {errs:?}");
    assert_eq!(ledger.requirements.len(), 1);
    assert_eq!(ledger.requirements[0].id, "ux-clean");
    assert_eq!(ledger.requirements[0].probe_name.as_deref(), Some("ui_clean"));
    assert_eq!(ledger.requirements[0].stake, 9);
    assert!(ledger.requirements[0].is_high_stake());
    ledger.set_probe_status("ui_clean", mochi::ledger::RequirementStatus::Pass);
    let (ledger2, errs2) = mochi::ledger::LivingLedger::reconcile_from_probes_dir(&probes_dir, &ledger)?;
    assert!(errs2.is_empty());
    assert_eq!(ledger2.requirements[0].status, mochi::ledger::RequirementStatus::Pass);

    // Malformed metadata (unknown key + out-of-range stake + missing rationale) produces strict errors
    fs::create_dir_all(probes_dir.join("bad_probe/public"))?;
    fs::write(probes_dir.join("bad_probe/probe.rs"), concat!(
        "//! @id: bad-1\n",
        "//! @sumary: typo key\n",
        "//! @context: test context\n",
        "//! @stake: 42\n",
        "fn main() {}\n"
    ))?;
    let (_, bad_errs) = mochi::ledger::LivingLedger::reconcile_from_probes_dir(&probes_dir, &ledger2)?;
    assert!(bad_errs.iter().any(|e| e.contains("unknown metadata key '@sumary'")));
    assert!(bad_errs.iter().any(|e| e.contains("@stake must be an integer 1..=10")));
    assert!(bad_errs.iter().any(|e| e.contains("missing required '@summary'")));

    // TUI Inline Question Card Tab Note Box focus & typing (Codex pattern: Note lives inside Question Card)
    let mut ui = AppState::from_config(&cfg, &UserSettings::default(), dir.path().join("cfg.json"));
    ui.wizard.active = false;
    assert_eq!(ui.chat_focus, mochi::tui_state::ChatFocus::Composer);
    ui.apply_update(mochi::tui_state::UiUpdate::QuestionReady(mochi::companion::ClarifyingQuestion {
        question: "Typography preference?".into(),
        options: vec!["Crisp sans".into(), "Monospace".into()],
        multi_select: false,
        note_prompt: "Why?".into(),
        clone_prediction: None,
    }));
    assert_eq!(ui.chat_focus, mochi::tui_state::ChatFocus::QuestionOptions);
    ui.handle_key(KeyCode::Tab, KeyModifiers::NONE);
    assert_eq!(ui.chat_focus, mochi::tui_state::ChatFocus::QuestionNote);
    for c in "prefer crisp typography".chars() { ui.handle_key(KeyCode::Char(c), KeyModifiers::NONE); }
    assert_eq!(ui.note_input, "prefer crisp typography");
    Ok(())
}

#[test]
fn causal_chain_clone_data_covers_all_three_sources_and_passes_train_dry_run() -> Result<()> {
    let dir = tempdir()?;
    let jsonl = dir.path().join("clone_training.jsonl");
    let mut store = RagStore::open(dir.path().join("rag.db"), BasisEmbedder.dim())?;

    record_qa_turn_with_media(Some((&mut store, &BasisEmbedder)), &jsonl, "habit-tracker", "c1",
        "Navigation layout?", &["Single screen".into(), "Sidebar".into()],
        "Single screen", "Sidebars distract me while checking off daily tasks", &[])?;
    record_escalation_verdict(Some((&mut store, &BasisEmbedder)), &jsonl, "habit-tracker", "judge",
        "Linear-style zero clutter check", true, "Clean hierarchy with zero extra badges")?;
    record_contradiction_resolution(Some((&mut store, &BasisEmbedder)), &jsonl, "habit-tracker", "appeal",
        "Auth wall vs offline CLI", "Probe expected login token while ledger requires offline first",
        "Drop auth wall", "Local single-user CLI has zero reason for login")?;

    let bd = dataset_breakdown(&jsonl)?;
    assert_eq!(bd.total, 3);
    assert_eq!(bd.companion_qa, 1);
    assert_eq!(bd.escalation_verdict, 1);
    assert_eq!(bd.contradiction_resolution, 1);
    assert_eq!(bd.with_causal_think, 3);
    assert_eq!(store.count()?, 3);

    let raw = fs::read_to_string(&jsonl)?;
    let first_line: serde_json::Value = serde_json::from_str(raw.lines().next().unwrap())?;
    let content = first_line["messages"][2]["content"].as_str().unwrap();
    let think_end = content.find("</think>").unwrap();
    let answer_pos = content.find("Single screen").unwrap();
    assert!(think_end < answer_pos);

    let out = std::process::Command::new("python3")
        .args(["clone/train_clone.py", "--dry-run", "--dataset"])
        .arg(&jsonl)
        .output()?;
    assert!(out.status.success(), "train_clone.py --dry-run failed: {}", String::from_utf8_lossy(&out.stderr));
    let dry_json = String::from_utf8_lossy(&out.stdout);
    assert!(dry_json.contains("mlx-community/Qwen3.5-2B-OptiQ-4bit"));
    assert!(dry_json.contains("\"with_causal_think\": 3"));
    let helper_check = std::process::Command::new("python3")
        .env("HTTPS_PROXY", "http://127.0.0.1:8080")
        .args(["-c", "import sys; sys.path.insert(0, 'clone'); import train_clone as tc; \
            ansi = '  \\x1b[38;5;244m   1\\x1b[0m    \\x1b[1;32m3.581 ▼\\x1b[0m\\n'; \
            assert tc.extract_mlx_loss({'status': 'success'}, ansi) == 3.581; \
            msg = tc.format_trainer_error(RuntimeError('ConnectError: [Errno 61] Connection refused'), 'm', 30); \
            assert 'HTTPS_PROXY=http://127.0.0.1:8080' in msg and 'retrying in 30s' in msg, msg"])
        .output()?;
    assert!(helper_check.status.success(), "train_clone helper check failed: {}", String::from_utf8_lossy(&helper_check.stderr));
    let _ = ClarifyingQuestion { question: "q".into(), options: vec![], multi_select: false, note_prompt: "".into(), clone_prediction: None };
    Ok(())
}

#[tokio::test]
async fn specifier_adjudicates_and_circuit_breaker_trips() -> Result<()> {
    struct NoopAdj;
    #[async_trait]
    impl SpecifierAdjudicator for NoopAdj {
        async fn adjudicate(&self, _: &Appeal) -> Result<AppealResolution> { unreachable!() }
    }
    let mut cb = CircuitBreaker::new(5);
    for expected in 1..=4 {
        assert!(matches!(cb.record_outcome("p", "r", false, "err"), CircuitState::Closed { streak } if streak == expected));
    }
    assert!(matches!(cb.record_outcome("p", "r", false, "e5"), CircuitState::Tripped { streak: 5, .. }));
    let rejected = cb.adjudicate_appeal(&Appeal {
        probe_name: "p".into(), request_id: "r".into(), is_executor_fault: true,
        flaw_description: "bug".into(), tried_and_failed: vec!["x".into()],
        commands_run: vec![], observed_evidence: String::new(),
        logical_proof: "valid proof text".into(), requested_resolution: String::new(),
    }, &NoopAdj).await?;
    assert!(matches!(rejected, AppealResolution::RejectedExecutorFault { .. }));

    // Stateful SpecifierSession actually edits probes/p/{probe.rs,public/r1.json} on disk via bash, compiles & validates it!
    let dir = tempdir()?;
    let cfg = MochiConfig::for_workspace(dir.path());
    let probes_dir = cfg.probes_dir();
    fs::create_dir_all(&probes_dir)?;
    let fixed_src = r####"//! @id: p-fixed
//! @summary: Fixed probe after valid Executor appeal
//! @rationale: Specifier fixed faulty expectation on disk
//! @context: Core adjudication test
//! @stake: 6
use std::io::Read;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--describe") {
        println!("{}", r#"{"name":"p","spec_code":"observed contains ok:true"}"#);
    } else if args.get(1).map(String::as_str) == Some("--check") {
        let mut s = String::new();
        let _ = std::io::stdin().read_to_string(&mut s);
        let obs = s.split("\"observed\":").nth(1).unwrap_or("");
        if obs.contains("\"ok\":true") { println!("ok"); } else { eprintln!("missing ok:true"); std::process::exit(1); }
    }
}
"####;
    let p_dir = probes_dir.join("p");
    let edit_cmd = format!(
        "mkdir -p {d}/public && cat <<'EOF' > {d}/probe.rs\n{fixed_src}EOF\ncat <<'EOF' > {d}/adapter\n#!/usr/bin/env python3\nimport json,sys,pathlib\nfor l in sys.stdin:\n r=json.loads(l)\n if r.get('op')=='finalize': print(json.dumps({{'id':r['id'],'ok':True,'output':{{}}}}),flush=True); break\n print(json.dumps({{'id':r['id'],'ok':True,'output':{{'ok':pathlib.Path('ready.txt').is_file()}}}}),flush=True)\nEOF\nchmod +x {d}/adapter\nprintf '%s' '{{\"action\":\"run\",\"payload\":{{}},\"expected\":{{\"ok\":true}}}}' > {d}/public/r1.json",
        d = p_dir.display()
    );
    let llm = Arc::new(MockLlmClient::new([
        ResponseItem::function_call("sp_1", "bash", serde_json::json!({"command": edit_cmd, "timeout_sec": 10, "reason": "update probe on disk after valid appeal"}).to_string()),
        ResponseItem::function_call("sp_2", "adjudicate_appeal", r#"{"resolution":"probe_fixed","explanation":"fixed on disk","question":null,"contradiction":null,"guidance":null,"smoke_observed":{"r1":{"ok":true}}}"#),
        ResponseItem::function_call("sp_3", "adjudicate_appeal", r#"{"resolution":"reject_appeal","explanation":null,"question":null,"contradiction":null,"guidance":"Prove why count cannot be 1","smoke_observed":null}"#),
    ]));
    let spec = ProbeHub::new().adjudicator(cfg, llm);
    let appeal = Appeal {
        probe_name: "p".into(), request_id: "r1".into(), is_executor_fault: false,
        flaw_description: "wrong".into(), tried_and_failed: vec!["tried".into()],
        commands_run: vec!["mochi probe run".into()], observed_evidence: "mismatch".into(),
        logical_proof: "contradiction proven".into(), requested_resolution: "fix probe".into(),
    };
    let res = spec.adjudicate(&appeal).await?;
    match res {
        AppealResolution::ProbeFixed { explanation, updated_probe } => {
            assert_eq!(explanation, "fixed on disk");
            let up = updated_probe.expect("compiled probe returned");
            assert_eq!(up.name, "p");
            assert!(up.probe_source_hash.is_some());
        }
        other => panic!("expected ProbeFixed, got {other:?}"),
    }
    assert!(matches!(spec.adjudicate(&appeal).await?, AppealResolution::RejectAppeal { guidance } if guidance.contains("Prove")));
    Ok(())
}

#[tokio::test]
async fn shell_timeout_probe_tamper_and_transcript_rollback() -> Result<()> {
    let dir = tempdir()?;
    let probe_path = dir.path().join("spec.json");
    fs::write(&probe_path, "{\"name\":\"ro\"}")?;
    let hashes = snapshot_probe_hashes(std::slice::from_ref(&probe_path))?;
    let pol = SandboxPolicy::disabled(dir.path());
    let drv = mochi::freehand::FreehandDriver::new(dir.path(), 5, 10_000, 0.75, pol.clone(), None, Some(hashes));
    assert!(drv.exec_bash_parallel(&[("echo ok".into(), 5)]).await.is_ok());
    assert!(drv.exec_bash_parallel(&[(format!("echo tampered > '{}'", probe_path.display()), 5)]).await.is_err());

    let to = run_bash_sandboxed_ms(dir.path(), "sleep 2", 120, 10, &pol, None).await?;
    assert!(to.timed_out);
    assert!(run_bash_sandboxed(dir.path(), "echo ok", 5, 10, &pol, None).await?.format_compact().contains("ok"));
    assert!(truncate_head_tail(&"a".repeat(200), 10, 10).contains("truncated"));

    // Model-marks / code-times-and-prunes: suffix-optimal KV-cache garbage collection
    let mut kv_t = Transcript::new("SYS", Some(dir.path().join(".mochi/transcript.jsonl")))?;
    kv_t.push(ResponseItem::user("initial request"))?;
    kv_t.push(ResponseItem::function_call("c_early", "bash", r#"{"command":"ls","timeout_sec":5}"#))?;
    kv_t.push(ResponseItem::function_call_output("c_early", "small ".repeat(40)))?;
    kv_t.push(ResponseItem::user("important context ".repeat(400)))?; // big kept suffix after c_early
    kv_t.push(ResponseItem::function_call("c_tail", "bash", r#"{"command":"cat big","timeout_sec":5}"#))?;
    kv_t.push(ResponseItem::function_call_output("c_tail", "x".repeat(8_000)))?; // huge tail waste
    assert_eq!(kv_t.mark_prunable("c_mark1", &["c_early".into()], Some("checked dir".into())), 1);
    assert!(kv_t.collect_marked_if_optimal(0.10, 10, false)?.is_none(), "early small mark must NOT break warm KV cache");
    // Small tail mark (~300 tokens) must wait & batch because B_block=2048 cache-block invalidation exceeds saving!
    kv_t.push(ResponseItem::function_call("c_small_tail", "bash", r#"{"command":"ls","timeout_sec":5}"#))?;
    kv_t.push(ResponseItem::function_call_output("c_small_tail", "y".repeat(1_200)))?;
    assert_eq!(kv_t.mark_prunable("c_mark_small", &["c_small_tail".into()], None), 1);
    assert!(kv_t.collect_marked_if_optimal(0.15, 12, false)?.is_none(), "small tail mark must batch instead of breaking KV block");
    // Heavy tail waste (~2,000+ tokens) crosses B_block=2048 break-even and prunes cleanly in one batch!
    assert_eq!(kv_t.mark_prunable("c_mark2", &["c_tail".into()], Some("read big log".into())), 1);
    let pruned = kv_t.collect_marked_if_optimal(0.15, 12, false)?.expect("heavy tail mark crosses KV break-even");
    assert!(pruned.tokens_saved > 1_500);
    assert_eq!(kv_t.pending_marked_count(), 1, "c_early stays preserved while tail batch was GC'd");
    // Forced GC reclaims remaining early mark cleanly
    assert!(kv_t.collect_marked_if_optimal(0.15, 12, true)?.is_some());
    assert_eq!(kv_t.pending_marked_count(), 0);

    // Cross-module integration: FreehandDriver::maybe_gc_or_compact -> SystemLogLlmClient::record_self_prune -> system.jsonl
    let log_path = dir.path().join("system.jsonl");
    let mock_llm: Arc<dyn LlmClient> = Arc::new(MockLlmClient::new(Vec::<&str>::new()));
    let sys_log = Arc::new(mochi::system_log::SystemLog::new(Some(log_path.clone()), None));
    let counter = mochi::system_log::SystemLogLlmClient::with_shared_and_log(
        mock_llm,
        Arc::new(std::sync::Mutex::new(mochi::system_log::TokenUsageTotals::default())),
        sys_log,
    )
    .with_run_context(
        std::time::Instant::now(),
        "test-model".into(),
        dir.path().to_path_buf(),
        None,
        None,
    );
    let mut sub_tx = Transcript::new("SYS", Some(dir.path().join(".mochi/sub_prune.jsonl")))?;
    sub_tx.push(ResponseItem::user("req"))?;
    sub_tx.push(ResponseItem::function_call("c_big", "bash", r#"{"command":"cat x","timeout_sec":5,"reason":"read x"}"#))?;
    sub_tx.push(ResponseItem::function_call_output("c_big", "z".repeat(10_000)))?;
    assert_eq!(sub_tx.mark_prunable("m_big", &["c_big".into()], Some("distilled".into())), 1);
    let mut meter = mochi::llm::ResourceMeter::new(64, 100_000);
    meter.turn = 2;
    let (pruned_ev, _) = drv.maybe_gc_or_compact(&mut sub_tx, &meter, &counter)?;
    assert!(pruned_ev.is_some());
    assert_eq!(counter.snapshot().self_prunes, 1);
    let events = mochi::system_log::read_system_log(&log_path)?;
    let last_summary = events.iter().rev().find_map(|e| match &e.kind {
        mochi::system_log::SystemEventKind::RunSummary(s) => Some(s),
        _ => None,
    }).expect("live RunSummary recorded");
    assert_eq!(last_summary.self_prunes, 1, "live system.jsonl must reflect subagent self_prunes");
    let built = counter.build_summary(
        "done".into(), "test-model".into(), 2, 0, 1, 1,
        std::time::Instant::now(), 0, 0, dir.path(),
    );
    assert_eq!(built.self_prunes, 1, "SystemLogLlmClient::build_summary must aggregate cross-agent self_prunes");

    let cfg = MochiConfig::for_workspace(dir.path());
    let mut ui = AppState::from_config(&cfg, &UserSettings::default(), dir.path().join("cfg.json"));
    assert!(ui.wizard.active);
    ui.handle_key(KeyCode::Escape, KeyModifiers::NONE);
    assert!(!ui.wizard.active);
    assert_eq!(ui.chat_focus, ChatFocus::Composer, "Chat must be modeless with Composer ready");
    ui.handle_key(KeyCode::Char('2'), KeyModifiers::CTRL);
    assert_eq!(ui.view, ActiveView::Probes);
    ui.handle_key(KeyCode::Char('1'), KeyModifiers::CTRL);
    assert_eq!(ui.view, ActiveView::Chat);
    for c in "Build app".chars() { ui.handle_key(KeyCode::Char(c), KeyModifiers::NONE); }
    assert!(matches!(ui.handle_key(KeyCode::Enter, KeyModifiers::NONE), Some(UiCommand::SendUserMessage { .. })));
    // Windows-safe smart Ctrl+C: first Ctrl+C cancels active turn; second (idle) shows Ctrl+Q hint without killing
    ui.handle_key(KeyCode::Char('c'), KeyModifiers::CTRL);
    assert!(!ui.busy && !ui.should_quit, "Ctrl+C during active turn cancels turn without killing");
    ui.handle_key(KeyCode::Char('c'), KeyModifiers::CTRL);
    assert!(!ui.should_quit, "idle Ctrl+C must not immediately kill the app");
    assert!(ui.drain_toasts().iter().any(|t| t.message.contains("Ctrl+Q")));
    ui.handle_key(KeyCode::Char('q'), KeyModifiers::CTRL);
    assert!(ui.should_quit);

    assert!(parse_clone_verdict(r#"{"passed":true,"reasoning":"clean"}"#).0);
    // Low-stake Judge MUST inject Persona + RAG few-shot examples when RAG is non-empty,
    // skip embedding when RAG is empty, never escalate on low confidence, and pass images to multimodal Clone + decider!
    struct PanicEmbedder;
    impl Embedder for PanicEmbedder {
        fn dim(&self) -> usize { 8 }
        fn embed_batch(&self, _texts: &[String]) -> Result<Vec<Vec<f32>>> { panic!("Empty RAG store must skip embedding!"); }
    }
    struct VisionClone { seen_images: Mutex<Vec<String>>, seen_systems: Mutex<Vec<String>> }
    #[async_trait]
    impl CloneBackend for VisionClone {
        async fn predict(&self, _: &str, _: &str) -> Result<String> { Ok("unused".into()) }
        async fn predict_multimodal(&self, sys: &str, _: &str, imgs: &[String]) -> Result<String> {
            self.seen_systems.lock().unwrap().push(sys.to_string());
            self.seen_images.lock().unwrap().extend(imgs.iter().cloned());
            Ok("<think>Too cramped like Notion</think>\nNah, way too cluttered for me.".into())
        }
    }
    let png_path = dir.path().join("hero.png");
    fs::write(&png_path, [0x89u8, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A])?;
    let out_with_img = serde_json::json!({"screenshot": png_path.display().to_string()});
    assert_eq!(extract_image_urls(&out_with_img).len(), 1);
    assert!(extract_image_urls(&out_with_img)[0].starts_with("data:image/png;base64,"));

    // Verify BOTH Decision API (`perplexity/pplx-decider-v1.3:free`) AND LLM fallback paths!
    let decider_llm = Arc::new(
        MockLlmClient::new([
            ResponseItem::function_call("d2", "decide_verdict", r#"{"passed":true,"reasoning":"User approved crisp layout"}"#),
        ])
        .with_decisions([(false, 0.12)]),
    );
    // 1) Empty RAG store skips embedding completely even on low-stake Judge
    let low_empty = CloneJudge::new(RagStore::open_in_memory(8)?, PanicEmbedder, VisionClone { seen_images: Mutex::new(Vec::new()), seen_systems: Mutex::new(Vec::new()) }, "Crisp Linear aesthetic", 0.65)
        .with_decider(Arc::clone(&decider_llm) as Arc<dyn LlmClient>, DEFAULT_DECIDER_MODEL, DeciderKind::Decision, DEFAULT_EXECUTOR_MODEL);
    assert!(matches!(low_empty.judge("Rounded corners", "", &out_with_img, false).await?, ConfidenceDecision::LowStakeVerdict { passed: false, reasoning } if reasoning.contains("p=0.12")));

    // 2) Populated RAG store injects BOTH Persona AND RAG few-shot examples on low-stake Judge (never escalating even with 0.99 threshold!)
    let mut pop_store = RagStore::open_in_memory(BasisEmbedder.dim())?;
    pop_store.add_message(&BasisEmbedder, "proj", "chat", "Rounded corners button radius", "PASS", "Prefer subtle 6px radius over pill buttons", "judge")?;
    let captured_sys = Arc::new(Mutex::new(Vec::<String>::new()));
    struct SpyClone(Arc<Mutex<Vec<String>>>);
    #[async_trait]
    impl CloneBackend for SpyClone {
        async fn predict(&self, _: &str, _: &str) -> Result<String> { Ok("PASS: ok".into()) }
        async fn predict_multimodal(&self, sys: &str, _: &str, _: &[String]) -> Result<String> {
            self.0.lock().unwrap().push(sys.to_string());
            Ok("PASS: matches subtle 6px radius taste".into())
        }
    }
    let low_rag = CloneJudge::new(pop_store, BasisEmbedder, SpyClone(Arc::clone(&captured_sys)), "Prefer crisp minimal UI", 0.99);
    assert!(matches!(low_rag.judge("Unrelated footer padding", "", &serde_json::json!({}), false).await?, ConfidenceDecision::LowStakeVerdict { passed: true, .. }));
    let sys_sent = captured_sys.lock().unwrap()[0].clone();
    assert!(sys_sent.contains("Prefer crisp minimal UI"), "Persona must be injected on low-stake Judge");
    assert!(sys_sent.contains("Prefer subtle 6px radius over pill buttons"), "RAG few-shot memory must be injected on low-stake Judge");

    let (user_ok, _) = decide_verdict(decider_llm.as_ref(), "liquid/lfm-3-1.7b:free", DeciderKind::Llm, DEFAULT_EXECUTOR_MODEL, "Hero layout", "Looks super crisp, ship it!", "user", Some("mochi:p1:c1:clone_verdict:esc-req_1")).await?;
    assert!(user_ok);
    assert_eq!(decider_llm.recorded_calls().last().and_then(|c| c.session_id.as_deref()), Some("mochi:p1:c1:clone_verdict:esc-req_1"));
    Ok(())
}

#[test]
fn continuous_clone_trainer_presets_ema_smoothing_and_tui_modal() -> Result<()> {
    use mochi::clone_trainer::{CloneTuneConfig, CloneTuneMetrics, CloneTunePreset, TrainerTelemetry};

    let def = CloneTuneConfig::default();
    assert_eq!(def.preset, CloneTunePreset::Feather);
    assert_eq!(def.rank, 4);
    assert_eq!(def.max_seq_length, 384);
    assert_eq!(def.batch_size, 1);
    assert!(def.grad_checkpoint);
    assert_eq!(def.mlx_cache_mb, 256);

    let fast = CloneTuneConfig::for_preset(CloneTunePreset::Fast);
    assert_eq!(fast.rank, 16);
    assert_eq!(fast.step_cooldown_ms, 0);

    // Dry-run continuous daemon emits valid NDJSON telemetry parsed by Rust + EMA smoothing
    let dir = tempdir()?;
    let jsonl = dir.path().join("clone_training.jsonl");
    record_qa_turn_with_media(None, &jsonl, "habits", "c1", "Layout?", &["Single".into()], "Single", "Less clutter", &[])?;
    let script = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("clone/train_clone.py");
    let out = std::process::Command::new("python3")
        .args([script.to_str().unwrap(), "--dataset", jsonl.to_str().unwrap(), "--preset", "feather", "--continuous", "--dry-run"])
        .output()?;
    assert!(out.status.success(), "train_clone.py continuous dry-run failed: {}", String::from_utf8_lossy(&out.stderr));
    let mut metrics = CloneTuneMetrics::new(&def);
    let mut parsed_count = 0usize;
    for line in String::from_utf8_lossy(&out.stdout).lines().filter(|l| !l.trim().is_empty()) {
        let ev: TrainerTelemetry = serde_json::from_str(line)?;
        metrics.ingest(&ev);
        metrics.tick_smooth();
        parsed_count += 1;
    }
    assert!(parsed_count >= 5);
    assert!(metrics.ema_loss.is_some());
    assert_eq!(metrics.preset, "feather");

    // View 3 (Clone Lab) switches presets & persists live clone_tune.json using simple keys (zero F-keys!)
    let cfg = MochiConfig::for_workspace(dir.path());
    let cfg_path = dir.path().join("config.json");
    let data_dir = dir.path().join("data");
    let mut ui = AppState::from_config_with_data_dir(&cfg, &UserSettings::default(), cfg_path.clone(), data_dir.clone());
    ui.handle_key(KeyCode::Escape, KeyModifiers::NONE);
    ui.handle_key(KeyCode::Char('3'), KeyModifiers::CTRL);
    assert_eq!(ui.view, ActiveView::Clone);
    ui.handle_key(KeyCode::Char('c'), KeyModifiers::NONE);
    assert_eq!(ui.settings.clone_tune.preset, CloneTunePreset::Balanced);
    assert!(CloneTuneConfig::live_config_path(&data_dir).exists());
    assert_eq!(UserSettings::load_from(&cfg_path)?.clone_tune.preset, CloneTunePreset::Balanced);
    ui.handle_key(KeyCode::Enter, KeyModifiers::NONE);
    assert!(ui.settings.clone_tune.paused);
    assert_eq!(ui.clone_metrics.state, "paused");
    Ok(())
}

#[tokio::test]
async fn bash_preserves_normal_outputs_verbatim_and_keeps_oversized_strictly_inline() -> Result<()> {
    let dir = tempdir()?;
    let scratch = dir.path().join("conv_scratch");
    fs::create_dir_all(&scratch)?;
    let mut pol = SandboxPolicy::disabled(dir.path());
    pol.conv_scratchpad = scratch.clone();

    // 1) Normal ~24 KiB output (above old 12 KiB cap, well below 64 KiB inline limit) returns 100% verbatim!
    let normal_file = dir.path().join("medium.txt");
    let mut normal_body = String::new();
    for i in 0..400 {
        normal_body.push_str(&format!("line-{i:04}: payload-alpha-beta-gamma-delta-epsilon-zeta\n"));
    }
    assert!(normal_body.len() > 20_000 && normal_body.len() < mochi::shell::INLINE_OUTPUT_LIMIT_BYTES);
    fs::write(&normal_file, &normal_body)?;
    let res = run_bash_sandboxed(dir.path(), "cat medium.txt", 5, 10, &pol, None).await?;
    assert_eq!(res.exit_code, Some(0));
    assert!(res.stdout.contains("line-0200: payload-alpha-beta"), "middle lines must never be truncated for normal outputs");
    assert!(!res.stdout.contains("omitted") && !res.stdout.contains("truncated"));

    // 2) Fast oversized ~90 KiB output (<=2s & >32 KiB) triggers Fast-Output Budget Guard strictly inline (zero spill files)!
    let big_file = dir.path().join("huge.txt");
    let mut big_body = String::new();
    for i in 0..1600 {
        if i == 800 {
            big_body.push_str("SENTINEL_MIDDLE_UTF8_日本語_🎯_LINE_0800\n");
        } else {
            big_body.push_str(&format!("row-{i:04}: αβγδ-0123456789-abcdefghijklmnopqrstuvwxyz-end\n"));
        }
    }
    assert!(big_body.len() > mochi::shell::INLINE_OUTPUT_LIMIT_BYTES);
    fs::write(&big_file, &big_body)?;
    let big_res = run_bash_sandboxed(dir.path(), "cat huge.txt", 5, 10, &pol, None).await?;
    assert_eq!(big_res.exit_code, Some(0));
    assert!(big_res.withheld_budget, "fast >32 KiB output must engage Fast-Output Budget Guard");
    assert!(big_res.stdout.is_empty(), "withheld fast dump must not flood stdout");
    assert!(big_res.stderr.contains("Output withheld:") && big_res.stderr.contains("targeted filtering"), "must return inline filter nudge: {}", big_res.stderr);
    assert!(!scratch.join("cmd_outputs").exists(), "bash must NEVER create cmd_outputs spill files");

    // 3) Slow oversized ~90 KiB output (>2s) bypasses Fast-Output Budget Guard and returns inline head+tail safely across UTF-8!
    let slow_res = run_bash_sandboxed(dir.path(), "sleep 2.1 && cat huge.txt", 10, 15, &pol, None).await?;
    assert_eq!(slow_res.exit_code, Some(0));
    assert!(!slow_res.withheld_budget, "slow >2s command must NOT be withheld");
    assert!(slow_res.stdout.contains("row-0000:"), "head preserved");
    assert!(slow_res.stdout.contains("row-1599:"), "tail preserved");
    assert!(slow_res.stdout.contains("omitted ") && slow_res.stdout.contains("targeted filtering"), "must truncate strictly inline: {}", slow_res.stdout);
    assert!(!scratch.join("cmd_outputs").exists(), "slow bash must NEVER create cmd_outputs spill files");
    Ok(())
}

#[tokio::test]
async fn mark_prunable_rejects_invalid_ids_and_preserves_tail_turn_across_gc() -> Result<()> {
    let dir = tempdir()?;
    let mut tx = Transcript::new("SYS", Some(dir.path().join(".mochi/tail_gc.jsonl")))?;
    tx.push(ResponseItem::user("fix streaming bug"))?;
    tx.push(ResponseItem::function_call("c_read1", "bash", r#"{"command":"rg -n think","timeout_sec":5}"#))?;
    tx.push_tagged_tool_output("c_read1", &"a".repeat(12_000), None)?;
    tx.push(ResponseItem::user("[WebResearch wr-1 done]:\nSummary of issues."))?;

    // 1. Invalid / empty / self call_ids are explicitly rejected in tool output.
    assert!(tx.apply_mark_prunable("m_empty", &[], None).starts_with("rejected:"));
    assert!(tx.apply_mark_prunable("m_bad", &["c999".into()], None).starts_with("rejected:"));
    assert!(tx.apply_mark_prunable("m_self", &["m_self".into()], None).starts_with("rejected:"));

    // 2. Mixed valid + unknown marks the valid one and explicitly reports the rejected ID.
    tx.push(ResponseItem::function_call(
        "m_tail",
        "mark_prunable",
        r#"{"call_ids":["c1","c999"],"note":"parser entry at L42"}"#,
    ))?;
    let ack = tx.apply_mark_prunable("m_tail", &["c1".into(), "c999".into()], Some("parser entry at L42".into()));
    assert!(ack.contains("ok (1 marked, 1 pending") && ack.contains("rejected unknown: c999"), "got: {ack}");
    tx.push(ResponseItem::function_call_output("m_tail", ack))?;
    // Re-marking an already-marked ID is explicitly rejected instead of returning ok.
    let re_ack = tx.apply_mark_prunable("m_dup", &["c1".into()], None);
    assert!(re_ack.starts_with("rejected:") && re_ack.contains("already marked: c1"), "got: {re_ack}");

    // 3. GC prunes c1 AND collects `m_tail` (zero duplicate note / zero few-shot `mark_prunable` pileup),
    // while appending a 1-line cue at the tail so the transcript does NOT end back on `[WebResearch wr-1 done]`.
    let pruned = tx.collect_marked_if_optimal(0.25, 12, false)?.expect("12KB waste must prune");
    assert!(pruned.tokens_saved > 2_000);
    assert!(
        !tx.items.iter().any(|it| matches!(it, ResponseItem::FunctionCall { call_id, .. } if call_id == "m_tail")),
        "housekeeping mark_prunable must be collected so it never duplicates notes or creates a few-shot loop"
    );
    assert!(
        matches!(tx.items.last(), Some(ResponseItem::Message { role: mochi::llm::MessageRole::User, content }) if content.contains("continue with next step")),
        "standalone tail prune with kept items after cut must append a 1-line continuation cue; got: {:?}",
        tx.items.last()
    );
    assert!(
        tx.items.iter().any(|it| matches!(it, ResponseItem::Message { content, .. } if content.contains("parser entry at L42"))),
        "prune note must be preserved once"
    );

    // 4. When standalone `mark_prunable` prunes the entire tail (zero kept items after cut_k),
    // ONLY the single `[Pruned ...: <note>]` sits at the tail (no duplicate note, no extra cue).
    tx.push(ResponseItem::function_call("c_next", "bash", r#"{"command":"python3 repro.py","timeout_sec":5}"#))?;
    tx.push_tagged_tool_output("c_next", &"b".repeat(12_000), None)?;
    tx.push(ResponseItem::function_call("m_next", "mark_prunable", r#"{"call_ids":["c2"],"note":"repro ok"}"#))?;
    let ack2 = tx.apply_mark_prunable("m_next", &["c2".into()], Some("repro ok".into()));
    tx.push(ResponseItem::function_call_output("m_next", ack2))?;

    assert!(tx.collect_marked_if_optimal(0.25, 12, false)?.is_some());
    assert!(
        !tx.items.iter().any(|it| matches!(it, ResponseItem::FunctionCall { call_id, .. } if call_id == "m_next")),
        "housekeeping mark_prunable (`m_next`) must be collected cleanly"
    );
    assert!(
        matches!(tx.items.last(), Some(ResponseItem::Message { role: mochi::llm::MessageRole::User, content }) if content.contains("repro ok") && !content.contains("continue with next step")),
        "pure tail prune puts the note once at the tail with zero duplication; got: {:?}",
        tx.items.last()
    );
    Ok(())
}

#[tokio::test]
async fn web_research_rejects_running_poll_and_completed_duplicate_spawn() -> Result<()> {
    use mochi::tool_guard::{GuardAgent, GuardContext};
    use mochi::web_research::{WebResearchManager, WebToolkit, handle_web_research_call_guarded};

    let dir = tempdir()?;
    let cfg = MochiConfig::for_workspace(dir.path());
    let mock_llm = Arc::new(MockLlmClient::new(vec!["Final synthesized report."]));
    let tk = WebToolkit::new(dir.path().to_path_buf(), 0, None);
    let mut mgr = WebResearchManager::new(
        Arc::clone(&mock_llm) as Arc<dyn LlmClient>,
        "mock-model".into(),
        tk,
        Some(dir.path().join("research")),
    );
    let gctx = GuardContext { contract_toml: "test task".into(), ..Default::default() };

    // 1. First spawn succeeds and signals dispatched_ok == true.
    let spawn1 = serde_json::json!({
        "objective": "Check DeepSeek R1 streaming spec", "why": "Need exact tool-call streaming format",
        "known_facts": [], "hypotheses": [], "artifacts": [],
        "requirements": ["Cite official docs"], "prohibitions": [], "non_goals": [],
        "expected_output": "Bullet list with official URLs", "done_when": ["Streaming schema verified"]
    }).to_string();
    let res1 = handle_web_research_call_guarded(
        GuardAgent::Specifier,
        &cfg,
        mock_llm.as_ref(),
        &gctx,
        &mut mgr,
        "web_research_spawn",
        &spawn1,
    )
    .await
    .expect("handled");
    assert!(res1.dispatched && !res1.blocked && res1.output == "ok (wr-1)", "unexpected: ({}, {})", res1.dispatched, res1.output);

    // 2. Duplicate spawn with equivalent whitespace/casing while running OR completed MUST reject with dispatched_ok == false!
    let done_notif = mgr.wait_for_next().await.expect("worker finishes");
    assert_eq!(done_notif.research_id, "wr-1");
    assert!(done_notif.ok);

    let spawn_dup = serde_json::json!({
        "objective": "  check  deepseek r1   streaming spec ", "why": "Same query repeated",
        "known_facts": [], "hypotheses": [], "artifacts": [],
        "requirements": ["Cite official docs"], "prohibitions": [], "non_goals": [],
        "expected_output": "Bullet list with official URLs", "done_when": ["Streaming schema verified"]
    }).to_string();
    let calls_before_dup = mock_llm.recorded_calls().len();
    let res_dup = handle_web_research_call_guarded(
        GuardAgent::Specifier,
        &cfg,
        mock_llm.as_ref(),
        &gctx,
        &mut mgr,
        "web_research_spawn",
        &spawn_dup,
    )
    .await
    .expect("handled");
    assert!(!res_dup.dispatched && res_dup.blocked, "completed duplicate spawn must NOT report dispatched=true");
    assert!(res_dup.output.contains("duplicate") && res_dup.output.contains("wr-1"), "got: {}", res_dup.output);
    assert_eq!(
        mock_llm.recorded_calls().len(),
        calls_before_dup,
        "duplicate web_research_spawn must reject at Stage 1 (0ms) with ZERO Stage-2 calls"
    );

    // 3. Unknown research_id on send and kill rejects at Stage 1 (0ms) with dispatched_ok == false.
    let send_bad = serde_json::json!({
        "research_id": "wr-99",
        "objective": "Check additional schema fields", "rationale": "Need missing field details",
        "new_facts": [], "requirements": ["Return missing field details"], "prohibitions": []
    }).to_string();
    let res_bad = handle_web_research_call_guarded(
        GuardAgent::Specifier,
        &cfg,
        mock_llm.as_ref(),
        &gctx,
        &mut mgr,
        "web_research_send",
        &send_bad,
    )
    .await
    .expect("handled");
    assert!(!res_bad.dispatched && res_bad.blocked && res_bad.output.contains("unknown research_id"));
    assert_eq!(
        mock_llm.recorded_calls().len(),
        calls_before_dup,
        "unknown research_id send must reject at Stage 1 (0ms) with ZERO Stage-2 calls"
    );

    let kill_bad = serde_json::json!({
        "research_id": "wr-99",
        "reason": "no longer needed for verification"
    }).to_string();
    let res_kill = handle_web_research_call_guarded(
        GuardAgent::Specifier,
        &cfg,
        mock_llm.as_ref(),
        &gctx,
        &mut mgr,
        "web_research_kill",
        &kill_bad,
    )
    .await
    .expect("handled");
    assert!(!res_kill.dispatched && res_kill.blocked && res_kill.output.contains("wr-99"));
    assert_eq!(mock_llm.recorded_calls().len(), calls_before_dup);
    Ok(())
}

#[test]
fn all_agent_tools_satisfy_openai_strict_schema_invariant() {
    use mochi::fast_path::direct_executor_tools;
    use mochi::openai_types::schema_is_openai_strict;
    use mochi::research::research_tools;
    use mochi::scheduler::schedule_tool_def;
    use mochi::tools::{
        companion_tools, executor_tools, exploiter_tools, specifier_adjudicate_tools,
        specifier_tools, system_enhancer_tools,
    };
    use mochi::web_research::{parent_web_research_tools, worker_web_tools};

    let suites: Vec<(&str, Vec<mochi::openai_types::ToolDefinition>)> = vec![
        ("companion_interactive", companion_tools(false, true)),
        ("companion_headless", companion_tools(true, true)),
        ("specifier", specifier_tools()),
        ("specifier_adjudicate", specifier_adjudicate_tools()),
        ("exploiter", exploiter_tools()),
        ("executor", executor_tools()),
        ("system_enhancer", system_enhancer_tools(true)),
        ("project_fact", research_tools()),
        ("web_research_parent_companion", parent_web_research_tools(true)),
        ("web_research_parent_worker", parent_web_research_tools(false)),
        ("web_research_worker", worker_web_tools()),
        ("direct_executor", direct_executor_tools()),
        ("schedule_parent", vec![schedule_tool_def(true)]),
        ("schedule_worker", vec![schedule_tool_def(false)]),
    ];
    let mut total = 0usize;
    for (suite, tools) in suites {
        for t in tools {
            total += 1;
            assert!(
                t.strict && schema_is_openai_strict(&t.parameters),
                "tool `{suite}.{}` MUST satisfy OpenAI strict schema invariant (strict={}, params={})",
                t.name,
                t.strict,
                t.parameters
            );
        }
    }
    assert!(total >= 30, "expected >=30 tool definitions across all 8 agents, got {total}");
}

#[test]
fn context_gate_reasoning_paired_gc_and_three_tier_resource_meter() -> Result<()> {
    use mochi::agent_runtime::ContextGate;
    use mochi::freehand::FreehandDriver;
    use mochi::llm::ResourceMeter;
    use mochi::sandbox::SandboxPolicy;
    use mochi::tool_guard::GuardAgent;
    use mochi::transcript::Transcript;

    // 1. ResourceMeter shows compact count-only unmarked stats and caps the prune gate at 64k on large windows.
    let mut meter = ResourceMeter::new(64, 100_000).with_compaction_ratio(0.75); // cut = 75,000, gate = 60,000
    assert_eq!(meter.context_gate_threshold(), 60_000);
    let big_meter = ResourceMeter::new(64, 800_000).with_compaction_ratio(0.75); // cut = 600,000, gate capped at 64,000
    assert_eq!(big_meter.context_gate_threshold(), 64_000);
    meter.turn = 6;
    meter.live_outputs = 7;
    meter.live_output_tokens = 8_000;
    meter.context_tokens = 20_000;
    let m_low = meter.format();
    assert!(m_low.contains("7 unmarked (~8,000 tok)") && !m_low.contains("c1,c2") && !m_low.contains("WARN"), "got: {m_low}");

    meter.context_tokens = 62_000; // >= 60,000 gate
    let m_high = meter.format();
    assert!(m_high.contains("WARN: prune gate (62,000/60,000 tok; 7 unmarked, ~8,000 tok)") && m_high.contains("call mark_prunable NOW"), "got: {m_high}");

    // 2. True 3-part live_prunable_stats() + reasoning-paired GC + ContextGate enforcement.
    let dir = tempdir()?;
    let cfg = MochiConfig::for_workspace(dir.path());
    let mut tx = Transcript::new("system prompt", None)?;
    // Turn A (2 calls: call_a1 + call_a2 paired with 1 Reasoning block) -> prune only call_a1 first: Reasoning MUST stay!
    tx.push(ResponseItem::Reasoning {
        id: Some("rs_a".into()),
        summary: vec![serde_json::json!("R".repeat(4_000))],
        content: None,
        encrypted_content: None,
    })?;
    tx.push(ResponseItem::function_call("call_a1", "bash", serde_json::json!({"command": "a".repeat(2_000), "reason": "step a1"}).to_string()))?;
    tx.push(ResponseItem::function_call("call_a2", "bash", serde_json::json!({"command": "b".repeat(2_000), "reason": "step a2"}).to_string()))?;
    tx.push_tagged_tool_output("call_a1", &"X".repeat(8_000), None)?;
    tx.push_tagged_tool_output("call_a2", &"Y".repeat(8_000), None)?;
    // Turn B..D (3 single-call turns each with paired Reasoning + large bash/output)
    for i in 1..=3 {
        let cid = format!("call_b{i}");
        tx.push(ResponseItem::Reasoning {
            id: Some(format!("rs_b{i}")),
            summary: vec![serde_json::json!("T".repeat(4_000))],
            content: None,
            encrypted_content: None,
        })?;
        tx.push(ResponseItem::function_call(&cid, "bash", serde_json::json!({"command": "c".repeat(2_000), "reason": "step b"}).to_string()))?;
        tx.push_tagged_tool_output(&cid, &"Z".repeat(8_000), None)?;
    }

    let (live_n, live_tok) = tx.live_prunable_stats();
    assert_eq!(live_n, 5);
    let outputs_only_tok: usize = tx.items.iter().filter(|it| it.is_function_call_output()).map(ResponseItem::estimated_tokens).sum();
    assert!(
        live_tok > outputs_only_tok + 4_000,
        "live_prunable_stats MUST include FunctionCall + paired Reasoning tokens (got {live_tok} vs outputs-only {outputs_only_tok})"
    );

    // Partial prune of Turn A (only c1 marked, c2 stays live): rs_a MUST be preserved!
    tx.push(ResponseItem::function_call("mk1", "mark_prunable", r#"{"call_ids":["c1"],"note":null}"#))?;
    let ack1 = tx.apply_mark_prunable_json("mk1", r#"{"call_ids":["c1"],"note":null}"#);
    tx.push(ResponseItem::function_call_output("mk1", ack1))?;
    let _ = tx.collect_marked_if_optimal(0.15, 8, true)?;
    assert!(
        tx.items.iter().any(|it| matches!(it, ResponseItem::Reasoning { id: Some(id), .. } if id == "rs_a")),
        "Reasoning block MUST be kept while sibling call_a2 is still live"
    );

    // ContextGate arms at >=80% of compaction_threshold (set tight threshold so current ~14k tok is ~86%).
    let mut gate_meter = ResourceMeter::new(64, 22_000).with_compaction_ratio(0.75); // cut = 16,500; 80% = 13,200
    tx.sync_meter(&mut gate_meter);
    assert!(gate_meter.context_tokens >= 13_200, "test setup needs >=80% context, got {}", gate_meter.context_tokens);
    let mut cg = ContextGate::new(GuardAgent::Executor);
    cg.before_llm_turn(&mut tx, &mut gate_meter)?;
    assert!(cg.is_armed(), "ContextGate must arm at >=80% with >=4 live outputs and >=6k reclaimable tok");
    assert!(
        tx.items.last().unwrap().text().contains("Event: Context Pressure"),
        "ContextGate must emit one Context Pressure envelope listing live [cN] handles"
    );

    let llm = MockLlmClient::new(Vec::<&str>::new());
    // Exploratory/mutating tools are blocked at Stage 1 (0ms, 0 LLM calls); terminal & prune tools stay allowed!
    let blk = cg.check_tool_allowed(&llm, "bash").expect("bash must be blocked when ContextGate is armed");
    assert!(blk.contains("Blocked [context_prune_required]"), "got: {blk}");
    assert!(cg.check_tool_allowed(&llm, "plan").is_some());
    assert!(cg.check_tool_allowed(&llm, "mark_prunable").is_none());
    assert!(cg.check_tool_allowed(&llm, "done").is_none());
    assert!(cg.check_tool_allowed(&llm, "publish_probe").is_none());
    assert_eq!(llm.recorded_calls().len(), 0, "ContextGate must use 0 LLM/Decision calls");

    // Now mark c2-c5 via inclusive range syntax (also verify reversed/hostile ranges reject cleanly!) ->
    // record_pruned disarms gate -> maybe_gc_or_compact sweeps IMMEDIATELY (force=true)
    // and drops ALL paired Reasoning blocks (rs_a, rs_b1..b3) without hitting emergency_compact!
    assert!(tx.apply_mark_prunable("mk_rev", &["c5-c2".into()], None).starts_with("rejected:"));
    assert!(tx.apply_mark_prunable("mk_huge", &["c1-c9999999".into()], None).starts_with("rejected:"));
    tx.push(ResponseItem::function_call("mk2", "mark_prunable", r#"{"call_ids":["c1-c5"],"note":"kept summary"}"#))?;
    let ack2 = tx.apply_mark_prunable_json("mk2", r#"{"call_ids":["c1-c5"],"note":"kept summary"}"#);
    assert!(ack2.starts_with("ok (4 marked"), "range overlapping already-GC'd c1 must mark remaining c2..c5 cleanly: {ack2}");
    tx.push(ResponseItem::function_call_output("mk2", ack2))?;
    cg.record_pruned(&gate_meter);
    assert!(!cg.is_armed(), "ContextGate must disarm after mark_prunable");

    let drv = FreehandDriver::new(dir.path(), 10, 22_000, 0.75, SandboxPolicy::from_config(&cfg), None, None);
    let (pruned, compacted) = drv.maybe_gc_or_compact(&mut tx, &gate_meter, &llm)?;
    assert!(pruned.is_some(), "maybe_gc_or_compact MUST sweep immediately at >=80% threshold");
    assert!(compacted.is_none(), "immediate sweep must prevent lossy emergency_compact");
    assert!(
        !tx.items.iter().any(|it| matches!(it, ResponseItem::Reasoning { .. })),
        "ALL paired Reasoning blocks whose calls were pruned MUST be reclaimed"
    );
    tx.sync_meter(&mut gate_meter);
    assert!(gate_meter.context_tokens < 4_000, "context must drop sharply after reasoning-paired GC, got {}", gate_meter.context_tokens);
    Ok(())
}

#[tokio::test]
async fn pillar3_web_research_failed_query_retryable_and_underscore_plugin_skills_discovered() -> Result<()> {
    use mochi::ext_router::ExtensionsStore;
    use mochi::protocol::DelegationPacket;
    use mochi::skills::discover_skills;
    use mochi::web_research::{WebResearchManager, WebToolkit};

    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    let data = tmp.path().join("data");
    fs::create_dir_all(&ws)?;

    // 1. Failed web_search query must NOT poison `queries_run` dedup so retries aren't falsely blocked!
    let mock_llm = Arc::new(MockLlmClient::new([
        ResponseItem::function_call("q1", "web_search", r#"{"query":"alpha retryable query","reason":"first attempt"}"#),
        ResponseItem::function_call("q2", "web_search", r#"{"query":"alpha retryable query","reason":"retry after transient failure"}"#),
        ResponseItem::assistant("Done after retry."),
    ]));
    // Disable all search backends (independent of host config.json) so web_search deterministically returns an error with zero network calls.
    let mut tk = WebToolkit::new(data.clone(), 0, None);
    tk.search = Arc::new(
        mochi::web_search::RustXngClient::new(data.clone(), 0, None)
            .with_exa(None, None)
            .with_tinyfish(None, None)
            .with_firecrawl(false, None, None)
            .with_freellmapi(None, None)
            .with_rustxng_enabled(false),
    );
    let mut mgr = WebResearchManager::new(
        Arc::clone(&mock_llm) as Arc<dyn LlmClient>,
        "mock-model".into(),
        tk,
        Some(tmp.path().join("research")),
    );
    let _rid = mgr.spawn_packet(&DelegationPacket::simple("retry test", "verify failed query not poisoned", "report", "done"), mochi::envelope::Entity::Specifier)?;
    let notif = mgr.wait_for_next().await.expect("worker finishes");
    assert!(notif.ok);
    let calls = mock_llm.recorded_calls();
    assert_eq!(calls.len(), 3);
    let q2_out = calls[2].input.iter().find_map(|it| match it {
        ResponseItem::FunctionCallOutput { call_id, output } if call_id == "q2" => Some(output.as_str()),
        _ => None,
    }).expect("q2 tool output recorded");
    assert!(!q2_out.contains("duplicate"), "failed web_search must NOT be recorded in queries_run dedup: {q2_out}");
    assert!(q2_out.contains("web_search error:"), "second attempt must actually execute web_search again: {q2_out}");

    // 2. Plugin directory containing underscores (`my_plugin`) must NOT be skipped during skill discovery!
    let skill_dir = data.join("extensions/plugins/my_plugin/skills/helper-skill");
    fs::create_dir_all(&skill_dir)?;
    fs::write(
        skill_dir.join("SKILL.md"),
        "---\nname: helper-skill\ndescription: Helper inside underscore plugin\n---\nUse this helper.\n",
    )?;
    let mut store = ExtensionsStore::default();
    store.plugins.insert("my_plugin".into(), mochi::ext_router::PluginRecord {
        name: "my_plugin".into(), version: "1.0.0".into(), description: "test".into(),
        enabled: true, source: "local".into(), skills: vec!["helper-skill".into()], mcps: vec![],
    });
    let discovered = discover_skills(&ws, &data, &store);
    assert!(
        discovered.iter().any(|s| s.name == "helper-skill"),
        "skills inside underscore-named plugin `my_plugin` must be discovered, got: {:?}",
        discovered.iter().map(|s| &s.name).collect::<Vec<_>>()
    );
    Ok(())
}

#[test]
fn transcript_gc_prevents_zero_prune_and_parallel_batch_corruption() -> Result<()> {
    use mochi::llm::MessageRole;

    fn assert_no_orphans_or_mid_batch_user(items: &[ResponseItem]) {
        let mut fc_pos: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
        let mut fco_pos: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
        for (idx, it) in items.iter().enumerate() {
            match it {
                ResponseItem::FunctionCall { call_id, .. } => { fc_pos.insert(call_id.as_str(), idx); }
                ResponseItem::FunctionCallOutput { call_id, .. } => { fco_pos.insert(call_id.as_str(), idx); }
                _ => {}
            }
        }
        assert_eq!(fc_pos.len(), fco_pos.len(), "FC/FCO count mismatch: fc={fc_pos:?} fco={fco_pos:?}");
        for (cid, &start) in &fc_pos {
            let &end = fco_pos.get(cid).unwrap_or_else(|| panic!("orphaned FunctionCall `{cid}`"));
            assert!(start < end, "FCO before FC for `{cid}`");
            for (i, mid) in items.iter().enumerate().take(end).skip(start + 1) {
                assert!(
                    !matches!(mid, ResponseItem::Message { role: MessageRole::User, .. }),
                    "User message wedged at index {i} between FC({cid})@{start} and FCO({cid})@{end}"
                );
            }
        }
        for cid in fco_pos.keys() {
            assert!(fc_pos.contains_key(cid), "orphaned FunctionCallOutput `{cid}`");
        }
    }

    // 1. Tail `mark_prunable` Reasoning must NEVER trigger a `0/0` self-prune when its target sits behind a large kept suffix.
    let mut tx0 = Transcript::new("SYS", None)?;
    tx0.push(ResponseItem::user("goal"))?;
    tx0.push(ResponseItem::function_call("c_old", "bash", r#"{"command":"ls","timeout_sec":5}"#))?;
    tx0.push_tagged_tool_output("c_old", "ok", None)?;
    tx0.push(ResponseItem::user("kept middle context ".repeat(1_500)))?;
    tx0.push(ResponseItem::Reasoning {
        id: Some("rs_tail_mk".into()),
        summary: vec![serde_json::json!("R".repeat(16_000))],
        content: None,
        encrypted_content: None,
    })?;
    tx0.push(ResponseItem::function_call("mk_tail", "mark_prunable", r#"{"call_ids":["c1"],"note":null}"#))?;
    let ack0 = tx0.apply_mark_prunable("mk_tail", &["c1".into()], None);
    tx0.push(ResponseItem::function_call_output("mk_tail", ack0))?;
    assert!(
        tx0.collect_marked_if_optimal(0.25, 2, false)?.is_none(),
        "tail mark_prunable Reasoning must NOT trigger a 0/0 self-prune when cutting at c_old is unprofitable"
    );
    assert_eq!(tx0.self_prune_count, 0);
    assert_eq!(tx0.pending_marked_count(), 1);
    assert_no_orphans_or_mid_batch_user(&tx0.items);
    // And when the horizon IS large enough that cutting back to c_old saves real tokens, it MUST prune c_old (never dropped_count == 0).
    let st0 = tx0.collect_marked_if_optimal(0.25, 12, false)?.expect("beneficial cut at c_old should prune");
    assert!(st0.dropped_count >= 1 && st0.tokens_saved > 0, "must never emit a 0/0 self-prune: {st0:?}");
    assert_no_orphans_or_mid_batch_user(&tx0.items);

    // 2a. Parallel batch `[Reasoning, FC(c1), FC(c2), FCO(c1), FCO(c2)]` with only c1 marked + note:
    // must NOT split FC/FCO or wedge PruneSummary between Reasoning/FC(c2) and FCO(c2).
    let mut tx_par = Transcript::new("SYS", None)?;
    tx_par.push(ResponseItem::user("start"))?;
    tx_par.push(ResponseItem::Reasoning {
        id: Some("rs_par".into()),
        summary: vec![serde_json::json!("parallel thought")],
        content: None,
        encrypted_content: None,
    })?;
    tx_par.push(ResponseItem::function_call("p_c1", "bash", r#"{"command":"cat big","timeout_sec":5}"#))?;
    tx_par.push(ResponseItem::function_call("p_c2", "bash", r#"{"command":"echo keep","timeout_sec":5}"#))?;
    tx_par.push_tagged_tool_output("p_c1", &"X".repeat(14_000), None)?;
    tx_par.push_tagged_tool_output("p_c2", "keep this output", None)?;
    assert_eq!(tx_par.mark_prunable("mk_par", &["c1".into()], Some("saved p_c1 fact".into())), 1);
    let stats_par = tx_par.collect_marked_if_optimal(0.25, 12, false)?.expect("14KB marked parallel output must prune");
    assert_eq!(stats_par.dropped_count, 1);
    assert!(stats_par.tokens_saved > 2_000);
    assert_no_orphans_or_mid_batch_user(&tx_par.items);
    assert!(!tx_par.items.iter().any(|it| matches!(it, ResponseItem::FunctionCall { call_id, .. } | ResponseItem::FunctionCallOutput { call_id, .. } if call_id == "p_c1")));
    assert!(tx_par.items.iter().any(|it| matches!(it, ResponseItem::Reasoning { id: Some(id), .. } if id == "rs_par")));
    let prune_pos = tx_par.items.iter().position(|it| it.text().contains("saved p_c1 fact")).expect("prune summary present");
    let rs_pos = tx_par.items.iter().position(|it| matches!(it, ResponseItem::Reasoning { id: Some(id), .. } if id == "rs_par")).expect("rs_par present");
    assert!(prune_pos < rs_pos, "PruneSummary ({prune_pos}) must sit at turn boundary BEFORE Reasoning ({rs_pos})");

    // 2b. Parallel batch with unmarked sibling FIRST `[FC(keep), FC(drop), FCO(keep), FCO(drop)]`:
    let mut tx_par2 = Transcript::new("SYS", None)?;
    tx_par2.push(ResponseItem::user("start"))?;
    tx_par2.push(ResponseItem::function_call("k_first", "bash", r#"{"command":"echo keep","timeout_sec":5}"#))?;
    tx_par2.push(ResponseItem::function_call("d_second", "bash", r#"{"command":"cat huge","timeout_sec":5}"#))?;
    tx_par2.push_tagged_tool_output("k_first", "keep", None)?;
    tx_par2.push_tagged_tool_output("d_second", &"Y".repeat(14_000), None)?;
    assert_eq!(tx_par2.mark_prunable("mk_par2", &["c2".into()], Some("dropped second sibling".into())), 1);
    let stats_par2 = tx_par2.collect_marked_if_optimal(0.25, 12, false)?.expect("marked second sibling must prune cleanly");
    assert_eq!(stats_par2.dropped_count, 1);
    assert_no_orphans_or_mid_batch_user(&tx_par2.items);

    // 3. `calibrated_should_compact` uses caller's calibrated token count even when raw estimate is lower.
    assert!(tx_par2.items.len() <= 5 || tx_par2.calibrated_should_compact(80_000, 100_000, 0.75));
    let mut tx_cal = Transcript::new("SYS", None)?;
    for i in 0..6 { tx_cal.push(ResponseItem::user(format!("turn {i}")))?; }
    assert!(!tx_cal.should_compact(100_000, 0.75));
    assert!(tx_cal.calibrated_should_compact(80_000, 100_000, 0.75));

    // 4. `emergency_compact` never leaves orphaned FunctionCalls or FunctionCallOutputs across parallel batches or pre-existing orphans.
    let mut tx_em = Transcript::new("SYS", None)?;
    tx_em.push(ResponseItem::user("goal"))?;
    for i in 0..4 {
        let cid = format!("e{i}");
        tx_em.push(ResponseItem::function_call(&cid, "bash", r#"{"command":"echo hi","timeout_sec":5}"#))?;
        tx_em.push_tagged_tool_output(&cid, &"Z".repeat(2_000), None)?;
    }
    // Existing orphans + trailing 3-way parallel batch (so `len - 4` lands mid-batch!)
    tx_em.push(ResponseItem::function_call("orphan_fc", "bash", r#"{"command":"aborted","timeout_sec":5}"#))?;
    tx_em.push(ResponseItem::function_call_output("orphan_fco", "dangling output"))?;
    for i in 1..=3 {
        tx_em.push(ResponseItem::function_call(format!("par_{i}"), "bash", r#"{"command":"echo p","timeout_sec":5}"#))?;
    }
    for i in 1..=3 {
        tx_em.push_tagged_tool_output(&format!("par_{i}"), &"W".repeat(1_600), None)?;
    }
    assert!(tx_em.emergency_compact(512, 0.5)?);
    assert_no_orphans_or_mid_batch_user(&tx_em.items);
    Ok(())
}

#[test]
fn circuit_breaker_dedup_identical_streaks_workspace_edit_and_reset_probe() {
    let mut cb = CircuitBreaker::new(3);
    let mut last_state = CircuitState::Closed { streak: 0 };
    for _ in 0..11 {
        last_state = cb.record_outcome("p1", "r1", false, "expected 42, got 0");
    }
    match last_state {
        CircuitState::Tripped { streak, history } => {
            assert_eq!(streak, 11);
            assert_eq!(history, vec!["11x identical: expected 42, got 0".to_string()]);
        }
        other => panic!("expected Tripped, got {other:?}"),
    }
    assert_eq!(cb.identical_no_edit_streak(Some("p1")), 11);
    assert_eq!(cb.identical_no_edit_streak(None), 11);
    assert_eq!(cb.identical_no_edit_streak(Some("other")), 0);

    // Distinct failure appends cleanly and resets identical_no_edit_streak to 1.
    match cb.record_outcome("p1", "r1", false, "segfault") {
        CircuitState::Tripped { streak, history } => {
            assert_eq!(streak, 12);
            assert_eq!(history, vec!["11x identical: expected 42, got 0".to_string(), "#12: segfault".to_string()]);
        }
        other => panic!("expected Tripped, got {other:?}"),
    }
    assert_eq!(cb.identical_no_edit_streak(Some("p1")), 1);

    for _ in 0..3 { let _ = cb.record_outcome("p1", "r2", false, "same err"); }
    for _ in 0..2 { let _ = cb.record_outcome("p2", "r1", false, "other err"); }
    assert_eq!(cb.identical_no_edit_streak(Some("p1")), 3);
    assert_eq!(cb.identical_no_edit_streak(Some("p2")), 2);
    assert_eq!(cb.identical_no_edit_streak(None), 3);

    // Editing workspace resets identical_no_edit_streak across all keys, without wiping total streak.
    cb.note_workspace_edited();
    assert_eq!(cb.identical_no_edit_streak(None), 0);
    assert!(matches!(cb.record_outcome("p1", "r2", false, "same err"), CircuitState::Tripped { streak: 4, .. }));
    assert_eq!(cb.identical_no_edit_streak(Some("p1")), 1);

    // `reset_probe` clears every request streak for that probe while preserving other probes.
    cb.reset_probe("p1");
    assert_eq!(cb.identical_no_edit_streak(Some("p1")), 0);
    assert!(matches!(cb.record_outcome("p1", "r1", false, "fresh"), CircuitState::Closed { streak: 1 }));
    assert!(matches!(cb.record_outcome("p2", "r1", false, "other err"), CircuitState::Tripped { streak: 3, .. }));
}

#[test]
fn probe_meta_baseline_already_passing_and_prompt_contracts() -> Result<()> {
    use mochi::envelope::Entity;
    use mochi::ledger::ProbeMeta;
    use mochi::prompts::{
        executor_system_prompt, exploiter_system_prompt, peers_legend,
        specifier_adjudicate_prompt, specifier_adjudicate_system_prompt, specifier_system_prompt,
    };

    // Legacy meta.json without `baseline_already_passing` deserializes cleanly as `false`.
    let legacy: ProbeMeta = serde_json::from_str(r#"{"id":"p","summary":"check"}"#)?;
    assert!(!legacy.baseline_already_passing);
    let mut reg = legacy;
    reg.baseline_already_passing = true;
    let rt: ProbeMeta = serde_json::from_str(&serde_json::to_string(&reg)?)?;
    assert!(rt.baseline_already_passing);

    // Prompt contracts: unwrap clarity, mandatory stderr, FastPathExecutor legend, appeal toolset, <3800B Specifier.
    let spec = specifier_system_prompt("", "/ws", "api", "/p/api", "/ps", "/cs", "/ca", "/e", "/ep", true, None);
    assert!(spec.len() < 3_800, "specifier_system_prompt exceeded 3800 bytes: {}", spec.len());
    assert!(spec.contains("observed = adapter[\"output\"]") && spec.contains("never double-wrapped"));
    assert!(spec.contains("stderr") && spec.contains("never silent exit 1"));
    assert!(spec.contains("/tmp") && spec.contains("vary `payload`"));

    let expl = exploiter_system_prompt("/ws", "api", "/p/api", "/cs", "/ps", "/e", "/ep", None);
    assert!(expl.contains("observed = adapter[\"output\"]") && expl.contains("{\"id\",\"ok\",\"output\"}"));
    assert!(expl.contains("case `payload`") && expl.contains("static default repo"));

    let exec = executor_system_prompt("", "[]", "/ps", "/cs", "/ca", "/e", "/ep", true, 5, None);
    assert!(exec.contains("observed = adapter[\"output\"]") && exec.contains("submit_appeal"));

    let fp = peers_legend(Entity::FastPathExecutor);
    assert!(!fp.contains("submit_appeal") && !fp.contains("ProbeUpdate") && !fp.contains("mochi probe run"));
    assert!(fp.contains("done"));

    let adj_sys = specifier_adjudicate_system_prompt("", "/ws", "api", "/p/api", "/ps", "/cs", "/ca", None);
    assert!(adj_sys.contains("adjudicate_appeal") && adj_sys.contains("never call `plan` or `publish_probe`"));
    let appeal = Appeal {
        probe_name: "api".into(), request_id: "r1".into(), is_executor_fault: false,
        flaw_description: "err".into(), tried_and_failed: vec![], commands_run: vec![],
        observed_evidence: "obs".into(), logical_proof: "proof".into(), requested_resolution: "fix".into(),
    };
    let adj_msg = specifier_adjudicate_prompt(&appeal, "/p");
    assert!(adj_msg.contains("never call `plan` or `publish_probe`"));
    Ok(())
}

#[test]
fn context_gate_disarms_on_compaction_and_zero_live_outputs_and_unarmed_prune() -> Result<()> {
    use mochi::agent_runtime::ContextGate;
    use mochi::llm::MockLlmClient;
    use mochi::tool_guard::GuardAgent;

    let llm = MockLlmClient::new(Vec::<mochi::llm::MockReply>::new());
    let mut tx = Transcript::new("SYS", None)?;
    let mut meter = ResourceMeter::new(50, 100_000);
    let mut gate = ContextGate::new(GuardAgent::Executor);

    // Voluntary prune while unarmed must NOT push out next_trigger_tokens!
    meter.context_tokens = 20_000;
    meter.live_outputs = 3;
    meter.live_output_tokens = 8_000;
    gate.record_pruned(&meter);

    // At the normal gate threshold (48k), gate MUST still arm (not suppressed by earlier voluntary prune).
    meter.context_tokens = meter.context_gate_threshold() + 1_000;
    meter.live_outputs = 4;
    meter.live_output_tokens = 10_000;
    gate.before_llm_turn(&mut tx, &mut meter)?;
    assert!(gate.check_tool_allowed(&llm, "bash").is_some(), "gate must block bash once armed");
    assert!(gate.check_tool_allowed(&llm, "mark_prunable").is_none(), "mark_prunable must always stay allowed");

    // Emergency compaction disarms the gate immediately (zero deadlock!).
    gate.reset_after_compaction();
    assert!(gate.check_tool_allowed(&llm, "bash").is_none(), "reset_after_compaction must disarm gate");

    // Re-arm, then drop live_outputs to 0 -> before_llm_turn auto-disarms cleanly!
    meter.context_tokens = meter.context_gate_threshold() + 1_000;
    meter.live_outputs = 4;
    meter.live_output_tokens = 10_000;
    gate.before_llm_turn(&mut tx, &mut meter)?;
    assert!(gate.check_tool_allowed(&llm, "bash").is_some());
    meter.context_tokens = meter.context_gate_threshold() + 1_000;
    meter.live_outputs = 0;
    meter.live_output_tokens = 0;
    gate.before_llm_turn(&mut tx, &mut meter)?;
    assert!(gate.check_tool_allowed(&llm, "bash").is_none(), "live_outputs == 0 must auto-disarm gate");
    Ok(())
}
