use anyhow::Result;
use async_trait::async_trait;
use opentui::input::{KeyCode, Modifiers as KeyModifiers};
use mochi::circuit::{Appeal, AppealResolution, SpecifierAdjudicator};
use mochi::config::{MochiConfig, UserSettings};
use mochi::llm::MockLlmClient;
use mochi::companion::{ClarifyingQuestion, Companion, UserAnswer};
use mochi::probe::ProbeSpec;
use mochi::sandbox::{
    AllowAllApprover, DenyAllApprover, PermissionApprover, PermissionDecision, PermissionRequest,
    SandboxBackend, SandboxPolicy, detect_sandbox_backend,
};
use mochi::session::SessionStore;
use mochi::shell::run_bash_sandboxed;
use mochi::tui_modals::PendingPermissionView;
use mochi::tui_state::{AppState, ChatUiAction, UiCommand, UiUpdate};
use mochi::worktree::run_parallel_worktrees;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;
use tempfile::tempdir;

struct NoopSpec;
#[async_trait]
impl SpecifierAdjudicator for NoopSpec {
    async fn adjudicate(&self, _: &Appeal) -> Result<AppealResolution> { unreachable!() }
}

struct GrantConvApprover { store: SessionStore, pid: String, cid: String }
#[async_trait]
impl PermissionApprover for GrantConvApprover {
    async fn approve(&self, req: &PermissionRequest) -> PermissionDecision {
        for p in &req.outside_paths { let _ = self.store.add_conversation_allowed_path(&self.pid, &self.cid, p.clone()); }
        PermissionDecision::AllowForConversation
    }
}

#[tokio::test]
async fn project_conversation_subconversation_hierarchy_and_cascade_delete() -> Result<()> {
    let dir = tempdir()?;
    let store = SessionStore::new(dir.path().join("appdata"));
    let root_a = dir.path().join("work_a/myapp");
    let root_b = dir.path().join("work_b/myapp");
    fs::create_dir_all(&root_a)?;
    fs::create_dir_all(&root_b)?;

    let proj_a = store.ensure_project(&root_a)?;
    let proj_b = store.ensure_project(&root_b)?;
    assert_eq!(proj_a.name, "myapp");
    assert_eq!(proj_b.name, "myapp");
    assert_ne!(proj_a.id, proj_b.id);
    assert!(store.project_scratchpad_dir(&proj_a.id).is_dir());

    let c1 = store.create_conversation(&proj_a.id, Some("Auth flow"))?;
    let c2 = store.create_conversation(&proj_a.id, Some("CLI polish"))?;
    assert_eq!(store.load_project(&proj_a.id)?.active_conversation_id.as_deref(), Some(c2.id.as_str()));

    let c1_sw = store.switch_conversation(&proj_a.id, &c1.id)?;
    assert_eq!(c1_sw.id, c1.id);
    let sample = dir.path().join("sketch.png");
    fs::write(&sample, b"fake-png-bytes")?;
    let attached = store.attach_asset(&proj_a.id, &c1.id, &sample)?;
    assert!(attached.starts_with(store.conv_assets_dir(&proj_a.id, &c1.id)));
    fs::write(store.conv_scratchpad_dir(&proj_a.id, &c1.id).join("notes.md"), "keep clean")?;

    let llm = Arc::new(MockLlmClient::new([mochi::llm::ResponseItem::function_call("q1", "ask_question", r#"{"question":"Auth style?","options":["Passkey","None"],"multi_select":false,"note_prompt":"Why does this auth style fit your workflow?","reason":"clarify user authentication preference before planning"}"#)]));
    let cfg1 = MochiConfig::for_workspace(&root_a).with_conversation(&store, &proj_a, &c1);
    let mut orch1 = Companion::new(cfg1.clone(), llm, None);
    let q = orch1.handle_user_message("Build my app", None, None).await?.question.expect("question");
    let _ = orch1.ingest_user_answer(&q, &UserAnswer::from_choice("None", Some("Local-first".into())), None, None, &proj_a.name, &c1.id).await?;

    store.register_subconversation(&proj_a.id, &c1.id, "specifier:p1", "specifier", "subconversations/specifier_p1.jsonl")?;
    fs::write(store.conversation_dir(&proj_a.id, &c1.id).join("subconversations/specifier_p1.jsonl"), "{\"role\":\"system\",\"content\":\"s\"}\n")?;
    store.register_subconversation(&proj_a.id, &c1.id, "executor:p1", "executor", "subconversations/executors/p1.jsonl")?;
    fs::write(store.executor_transcript_path(&proj_a.id, &c1.id, "p1"), "{\"role\":\"user\",\"content\":\"hi\"}\n")?;

    // Reopening c1 loads persisted companion history; c2 stays isolated
    let orch1_reloaded = Companion::new(cfg1.clone(), Arc::new(MockLlmClient::new([""; 0])), None);
    assert_eq!(orch1_reloaded.history().len(), 3);
    let cfg2 = MochiConfig::for_workspace(&root_a).with_conversation(&store, &proj_a, &c2);
    let orch2 = Companion::new(cfg2, Arc::new(MockLlmClient::new([""; 0])), None);
    assert!(orch2.history().is_empty());

    let renamed = store.rename_conversation(&proj_a.id, &c1.id, "Auth v2")?;
    assert_eq!(store.resolve_conversation(&proj_a.id, "Auth v2")?.id, renamed.id);

    // Cascade delete removes parent conversation AND all sub-conversations, assets, scratchpad
    store.delete_conversation(&proj_a.id, "Auth v2")?;
    assert!(!store.conversation_dir(&proj_a.id, &c1.id).exists());
    assert_eq!(store.load_project(&proj_a.id)?.active_conversation_id.as_deref(), Some(c2.id.as_str()));
    assert!(store.conversation_dir(&proj_a.id, &c2.id).exists());
    assert!(store.project_dir(&proj_b.id).exists());
    Ok(())
}

#[tokio::test]
async fn parallel_worktree_executors_persist_subconversations_inside_parent() -> Result<()> {
    let dir = tempdir()?;
    let store = SessionStore::new(dir.path().join("appdata"));
    let ws = dir.path().join("repo");
    fs::create_dir_all(&ws)?;
    assert!(Command::new("git").args(["init", "-q"]).current_dir(&ws).status()?.success());
    fs::write(ws.join("README.txt"), "base\n")?;
    assert!(Command::new("git").args(["add", "README.txt"]).current_dir(&ws).status()?.success());
    assert!(Command::new("git").args(["-c", "user.name=T", "-c", "user.email=t@t", "commit", "-q", "-m", "init"]).current_dir(&ws).status()?.success());

    let proj = store.ensure_project(&ws)?;
    let conv = store.create_conversation(&proj.id, Some("Parallel Probes"))?;
    let cfg = MochiConfig::for_workspace(&ws).with_conversation(&store, &proj, &conv);
    let probes = vec![
        (None, ProbeSpec { name: "probe_alpha".into(), summary: None, context: None, spec_code: String::new(), probe_dir: None, probe_source_path: None, probe_binary: None, probe_source_hash: None, constraints: vec![], requests: vec![] }),
        (None, ProbeSpec { name: "probe_beta".into(), summary: None, context: None, spec_code: String::new(), probe_dir: None, probe_source_path: None, probe_binary: None, probe_source_hash: None, constraints: vec![], requests: vec![] }),
    ];
    let p1 = mochi::llm::ResponseItem::function_call("p1", "plan", mochi::protocol::sample_plan_json(false, &[]));
    let p2 = mochi::llm::ResponseItem::function_call("p2", "plan", mochi::protocol::sample_plan_json(true, &[]));
    let llm = Arc::new(
        MockLlmClient::new(Vec::<Vec<mochi::llm::ResponseItem>>::new())
            .with_responses_for("probe_alpha", [
                vec![p1.clone(), mochi::llm::ResponseItem::function_call("b1", "bash", r#"{"command":"echo alpha > alpha.txt","timeout_sec":5,"reason":"create alpha.txt deliverable in worktree"}"#)],
                vec![p2.clone(), mochi::llm::ResponseItem::function_call("d1", "done", r#"{"summary":"alpha deliverable written","reason":"alpha.txt created and verified in isolated worktree"}"#)],
            ])
            .with_responses_for("probe_beta", [
                vec![p1, mochi::llm::ResponseItem::function_call("b2", "bash", r#"{"command":"echo beta > beta.txt","timeout_sec":5,"reason":"create beta.txt deliverable in worktree"}"#)],
                vec![p2, mochi::llm::ResponseItem::function_call("d2", "done", r#"{"summary":"beta deliverable written","reason":"beta.txt created and verified in isolated worktree"}"#)],
            ]),
    );
    let res = run_parallel_worktrees(&cfg, llm, probes, None, Arc::new(NoopSpec), "parallel files", 2, None, None, None).await?;
    assert_eq!(res.len(), 2);
    assert!(res.iter().all(|r| r.merged));
    assert!(store.executor_transcript_path(&proj.id, &conv.id, "probe_alpha").exists());
    assert!(store.executor_transcript_path(&proj.id, &conv.id, "probe_beta").exists());
    let updated = store.load_conversation(&proj.id, &conv.id)?;
    assert_eq!(updated.subconversations.len(), 2);

    store.delete_conversation(&proj.id, &conv.id)?;
    assert!(!store.conversation_dir(&proj.id, &conv.id).exists());
    Ok(())
}

#[tokio::test]
async fn procage_sandbox_restricts_bash_and_supports_user_allowance() -> Result<()> {
    let dir = tempdir()?;
    let store = SessionStore::new(dir.path().join("appdata"));
    let ws = dir.path().join("proj");
    let outside = dir.path().join("outside_secret");
    fs::create_dir_all(&ws)?;
    fs::create_dir_all(&outside)?;
    let secret = outside.join("secret.txt");
    fs::write(&secret, "TOP_SECRET\n")?;

    let proj = store.ensure_project(&ws)?;
    let conv1 = store.create_conversation(&proj.id, Some("Conv 1"))?;
    let conv2 = store.create_conversation(&proj.id, Some("Conv 2"))?;
    let cfg1 = MochiConfig::for_workspace(&ws).with_conversation(&store, &proj, &conv1);
    let pol1 = SandboxPolicy::from_config(&cfg1);

    // Allowed: project dir, scratchpads, assets, and /tmp
    let ok = run_bash_sandboxed(&ws, "echo hi > in_proj.txt && echo p > \"$MOCHI_PROJECT_SCRATCHPAD/p.txt\" && echo c > \"$MOCHI_CONV_SCRATCHPAD/c.txt\" && echo a > \"$MOCHI_CONV_ASSETS/a.txt\" && cat in_proj.txt", 10, 30, &pol1, Some(&DenyAllApprover)).await?;
    assert_eq!(ok.exit_code, Some(0), "stderr: {}", ok.stderr);
    assert!(ok.stdout.contains("hi"));

    // Denied outside read & write by OS kernel procage sandbox + DenyAllApprover
    let d1 = run_bash_sandboxed(&ws, &format!("cat {}", secret.display()), 10, 30, &pol1, Some(&DenyAllApprover)).await?;
    assert_ne!(d1.exit_code, Some(0), "outside read must be blocked by sandbox");
    assert!(!d1.stdout.contains("TOP_SECRET"));
    assert!(d1.stderr.contains("SANDBOX DENIED") || d1.stderr.contains("Operation not permitted"), "stderr: {}", d1.stderr);
    let d2 = run_bash_sandboxed(&ws, &format!("echo x > {}/hack.txt", outside.display()), 10, 30, &pol1, Some(&DenyAllApprover)).await?;
    assert_ne!(d2.exit_code, Some(0), "outside write must be blocked by sandbox");

    // Obfuscated escape + secret env scrubbing MUST run under procage on macOS/Linux (never silently skip)
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        assert_eq!(detect_sandbox_backend(), SandboxBackend::Procage, "procage kernel sandbox is required on macOS/Linux");
        let rel_no_slash = outside.canonicalize()?.to_string_lossy().trim_start_matches('/').to_string();
        let obf = format!("python3 -c \"import sys; p=chr(47)+sys.argv[1]+'/secret.txt'; print(open(p).read())\" '{rel_no_slash}'");
        let r = run_bash_sandboxed(&ws, &obf, 10, 30, &pol1, None).await?;
        assert_ne!(r.exit_code, Some(0), "kernel sandbox must block obfuscated escape");
        assert!(!r.stdout.contains("TOP_SECRET"));

        unsafe { std::env::set_var("OPENROUTER_API_KEY", "sk-test-scrubbed"); }
        let env_r = run_bash_sandboxed(&ws, "printf '%s' \"${OPENROUTER_API_KEY:-SCRUBBED}\"", 10, 30, &pol1, Some(&DenyAllApprover)).await?;
        assert_eq!(env_r.stdout.trim(), "SCRUBBED");
    }

    // AllowOnce grants single run only; next DenyAll run still blocked
    let once = run_bash_sandboxed(&ws, &format!("cat {}", secret.display()), 10, 30, &pol1, Some(&AllowAllApprover)).await?;
    assert_eq!(once.exit_code, Some(0), "stderr: {}", once.stderr);
    assert!(once.stdout.contains("TOP_SECRET"));
    let again_denied = run_bash_sandboxed(&ws, &format!("cat {}", secret.display()), 10, 30, &pol1, Some(&DenyAllApprover)).await?;
    assert_ne!(again_denied.exit_code, Some(0));
    assert!(!again_denied.stdout.contains("TOP_SECRET"));

    // AllowForConversation persists in conversation.json; unlocks conv1 while conv2 stays blocked
    let app_conv = GrantConvApprover { store: store.clone(), pid: proj.id.clone(), cid: conv1.id.clone() };
    let r_c = run_bash_sandboxed(&ws, &format!("cat {}", secret.display()), 10, 30, &pol1, Some(&app_conv)).await?;
    assert_eq!(r_c.exit_code, Some(0), "stderr: {}", r_c.stderr);
    let pol1_reloaded = SandboxPolicy::from_config(&MochiConfig::for_workspace(&ws).with_conversation(&store, &proj, &store.load_conversation(&proj.id, &conv1.id)?));
    assert_eq!(run_bash_sandboxed(&ws, &format!("cat {}", secret.display()), 10, 30, &pol1_reloaded, Some(&DenyAllApprover)).await?.exit_code, Some(0));
    let pol2 = SandboxPolicy::from_config(&MochiConfig::for_workspace(&ws).with_conversation(&store, &proj, &store.load_conversation(&proj.id, &conv2.id)?));
    assert_ne!(run_bash_sandboxed(&ws, &format!("cat {}", secret.display()), 10, 30, &pol2, Some(&DenyAllApprover)).await?.exit_code, Some(0));

    // AllowForProject unlocks all conversations in project
    let proj_upd = store.add_project_allowed_path(&proj.id, outside.clone())?;
    let pol2_proj = SandboxPolicy::from_config(&MochiConfig::for_workspace(&ws).with_conversation(&store, &proj_upd, &store.load_conversation(&proj.id, &conv2.id)?));
    assert_eq!(run_bash_sandboxed(&ws, &format!("cat {}", secret.display()), 10, 30, &pol2_proj, Some(&DenyAllApprover)).await?.exit_code, Some(0));
    Ok(())
}

#[test]
fn tui_slash_commands_and_permission_modal_state() -> Result<()> {
    let dir = tempdir()?;
    let cfg = MochiConfig::for_workspace(dir.path());
    let mut ui = AppState::from_config(&cfg, &UserSettings::default(), dir.path().join("cfg.json"));
    ui.handle_key(KeyCode::Escape, KeyModifiers::NONE);

    let type_line = |ui: &mut AppState, s: &str| -> Option<UiCommand> {
        for c in s.chars() { ui.handle_key(KeyCode::Char(c), KeyModifiers::NONE); }
        ui.handle_key(KeyCode::Enter, KeyModifiers::NONE)
    };
    assert!(matches!(type_line(&mut ui, "/chats"), Some(UiCommand::ManageChat(ChatUiAction::List))));
    assert!(matches!(type_line(&mut ui, "/new Auth"), Some(UiCommand::ManageChat(ChatUiAction::New(Some(t)))) if t == "Auth"));
    assert!(matches!(type_line(&mut ui, "/switch c1"), Some(UiCommand::ManageChat(ChatUiAction::Switch(q))) if q == "c1"));
    assert!(matches!(type_line(&mut ui, "/rename V2"), Some(UiCommand::ManageChat(ChatUiAction::Rename(t))) if t == "V2"));
    assert!(matches!(type_line(&mut ui, "/delete c1"), Some(UiCommand::ManageChat(ChatUiAction::Delete(q))) if q == "c1"));
    assert!(matches!(type_line(&mut ui, "/attach /tmp/a.png"), Some(UiCommand::ManageChat(ChatUiAction::Attach(p))) if p == *"/tmp/a.png"));
    assert!(matches!(type_line(&mut ui, "/allow /tmp/ext"), Some(UiCommand::ManageChat(ChatUiAction::Allow(p))) if p == *"/tmp/ext"));

    ui.apply_update(UiUpdate::PermissionNeeded(PendingPermissionView { paths: vec![PathBuf::from("/etc/hosts")], command: "cat /etc/hosts".into(), reason: "test".into() }));
    assert!(ui.pending_permission.is_some());
    assert!(matches!(ui.handle_key(KeyCode::Char('c'), KeyModifiers::NONE), Some(UiCommand::ReplyPermission(PermissionDecision::AllowForConversation))));
    assert!(ui.pending_permission.is_none());
    let _ = ClarifyingQuestion { question: "".into(), options: vec![], multi_select: false, note_prompt: "".into(), clone_prediction: None };
    Ok(())
}

#[test]
fn setup_readiness_embedded_clone_and_tui_wizard_auto_open() -> Result<()> {
    use mochi::embedder_policy::{EmbedderBackend, EmbedderManifest};
    use mochi::setup::{check_readiness, ensure_clone_runtime_dir, models_dir};

    let dir = tempdir()?;
    let data_dir = dir.path().join("appdata");
    let cfg_path = data_dir.join("config.json");
    let cfg = MochiConfig::for_workspace(dir.path());

    // 1. Key set in memory but config.json, model, and Clone .venv missing -> wizard MUST auto-open
    let mut settings = UserSettings::default();
    settings.set_api_key_for("openrouter", "sk-or-v1-test1234567890".into());
    let r0 = check_readiness(&cfg_path, &data_dir, &settings);
    assert!(!r0.is_complete());
    assert!(!r0.config_exists && !r0.embedding_model_installed && !r0.clone_runtime_synced);
    let ui_incomplete = AppState::from_config_with_data_dir(&cfg, &settings, cfg_path.clone(), data_dir.clone());
    assert!(ui_incomplete.wizard.active, "wizard must auto-open when resources/config are incomplete");

    // 2. Save config.json, materialize embedded clone scripts + fake .venv, and place model files in resources/models/
    settings.save_to(&cfg_path)?;
    let cdir = ensure_clone_runtime_dir(&data_dir)?;
    assert!(cdir.join("pyproject.toml").is_file() && cdir.join("serve_clone.py").is_file() && cdir.join("train_clone.py").is_file());
    fs::create_dir_all(cdir.join(".venv"))?;
    let mdir = models_dir(&data_dir);
    fs::create_dir_all(mdir.join("nomic"))?;
    fs::write(mdir.join("nomic/model_quantized.onnx"), b"onnx")?;
    EmbedderManifest { backend: EmbedderBackend::NomicVlV15, dim: 256 }.save(&mdir)?;
    let rx_bin = mochi::web_search::rustxng_bin_path(&data_dir);
    fs::create_dir_all(rx_bin.parent().unwrap())?;
    fs::write(&rx_bin, b"#!/bin/sh\n")?;

    let r1 = check_readiness(&cfg_path, &data_dir, &settings);
    assert!(r1.config_exists && r1.api_key_set && r1.provider_valid && r1.embedding_model_installed && r1.clone_runtime_synced && r1.rustxng_installed);
    if r1.has_rustc && r1.has_git && r1.has_uv {
        assert!(r1.is_complete());
        let ui_ready = AppState::from_config_with_data_dir(&cfg, &settings, cfg_path, data_dir);
        assert!(!ui_ready.wizard.active, "wizard should stay closed when fully configured");
    }
    Ok(())
}

#[test]
fn uninstall_flags_default_models_data_and_all() -> Result<()> {
    use mochi::setup::{clone_runtime_dir, ensure_clone_runtime_dir, models_dir, uninstall_dirs};

    let dir = tempdir()?;
    let app = dir.path().join("mochi_app");
    let seed = || -> Result<()> {
        fs::create_dir_all(models_dir(&app))?;
        fs::write(models_dir(&app).join("m.gguf"), b"w")?;
        let _ = ensure_clone_runtime_dir(&app)?;
        fs::write(app.join("config.json"), "{}")?;
        fs::write(app.join("PERSONA.md"), "taste")?;
        fs::write(app.join("rag.db"), "db")?;
        Ok(())
    };

    // 1. Default: keeps config, models, resources, and data
    seed()?;
    assert!(uninstall_dirs(&app, &app, false, false, false)?.is_empty());
    assert!(app.join("config.json").is_file() && models_dir(&app).join("m.gguf").is_file() && app.join("rag.db").is_file());

    // 2. --delete-models: deletes models, keeps config, clone resources & data
    let rm_m = uninstall_dirs(&app, &app, false, true, false)?;
    assert!(!rm_m.is_empty());
    assert!(!models_dir(&app).exists());
    assert!(app.join("config.json").is_file() && clone_runtime_dir(&app).is_dir() && app.join("rag.db").is_file());

    // 3. --delete-data: deletes config, clone resources & data, keeps models
    seed()?;
    let rm_d = uninstall_dirs(&app, &app, false, false, true)?;
    assert!(!rm_d.is_empty());
    assert!(models_dir(&app).join("m.gguf").is_file());
    assert!(!app.join("config.json").exists() && !app.join("rag.db").exists() && !clone_runtime_dir(&app).exists());

    // 4. --all (--delete-models --delete-data): deletes everything
    seed()?;
    let rm_all = uninstall_dirs(&app, &app, false, true, true)?;
    assert!(!rm_all.is_empty() && !app.exists());
    Ok(())
}

#[tokio::test]
async fn specifier_workspace_readonly_sandbox_allows_reads_and_probes_blocks_workspace_writes() -> Result<()> {
    use mochi::prompts::{companion_system_prompt, executor_system_prompt, specifier_system_prompt};
    use mochi::sandbox::{SandboxBackend, SandboxPolicy, detect_sandbox_backend, run_caged_command};

    let tmp = tempdir()?;
    let ws = tmp.path().join("workspace");
    let data = tmp.path().join("mochi_data");
    fs::create_dir_all(&ws)?;
    fs::write(ws.join("orders_q3.csv"), "id,amount\n1,42.50\n")?;

    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.project_data_dir = data.join("proj");
    cfg.conversation_dir = data.join("proj/conv");
    cfg.state_dir = cfg.conversation_dir.clone();
    fs::create_dir_all(cfg.probes_dir())?;

    let comp_prompt = companion_system_prompt(
        "concise", &ws.display().to_string(), "/tmp/cs", "/tmp/ps", "/tmp/ca", "/tmp/ext", "/tmp/eph", true, false, Some("/tmp/comp_full.jsonl"),
    );
    assert!(comp_prompt.contains(&ws.display().to_string()));
    assert!(comp_prompt.contains("Never implement deliverables or author `.rs` Probes yourself"));
    assert!(comp_prompt.contains("offline"));
    assert!(comp_prompt.contains("`ask_project_fact`"));
    assert!(comp_prompt.contains("/tmp/comp_full.jsonl"));

    let probe_prompt = specifier_system_prompt(
        "concise", &ws.display().to_string(), "orders", &cfg.probes_dir().join("orders").display().to_string(),
        "/tmp/ps", "/tmp/cs", "/tmp/ca", "/tmp/ext", "/tmp/eph", true, Some("/tmp/spec_orders_full.jsonl"),
    );
    assert!(probe_prompt.contains("Probe Folder Layout"));
    assert!(probe_prompt.contains("//! @deps:"));
    assert!(probe_prompt.contains("/tmp/spec_orders_full.jsonl"));
    assert!(probe_prompt.contains("Equivalence goal (`Probe pass == Task pass`)"));
    assert!(probe_prompt.contains("public/<case_id>.json"));

    let exec_prompt = executor_system_prompt("concise", "[]", "/tmp/ps", "/tmp/cs", "/tmp/ca", "/tmp/ext", "/tmp/eph", true, 3, Some("/tmp/exec_full.jsonl"));
    assert!(exec_prompt.contains("/tmp/cs") && exec_prompt.contains("/tmp/ps") && exec_prompt.contains("Keep temp files out of workspace"));
    assert!(exec_prompt.contains("/tmp/exec_full.jsonl"));
    assert!(exec_prompt.contains("Engineering protocol:"));
    assert!(exec_prompt.contains("estimate unaided limits"));
    assert!(exec_prompt.contains("Causal reflection:"));

    let probe_dir = cfg.probes_dir().join("p");
    fs::create_dir_all(&probe_dir)?;
    let probe_path = probe_dir.join("probe.rs");
    let policy = SandboxPolicy::from_config(&cfg)
        .with_workspace_readonly(true);
    policy.add_allowed_path(probe_dir.clone());
    assert!(policy.workspace_readonly);

    // Reading workspace via relative path succeeds
    let read_out = run_caged_command(&ws, "cat orders_q3.csv", 5_000, &policy, &[]).await?;
    assert_eq!(read_out.exit_code, Some(0));
    assert!(String::from_utf8_lossy(&read_out.stdout_bytes).contains("42.50"));

    // Writing the assigned Probe folder (probe.rs + public/ + private/) inside probes_dir succeeds
    let write_probe = run_caged_command(
        &ws,
        &format!("mkdir -p '{d}/public' '{d}/private' && printf '// probe\\n' > '{p}' && printf '{{}}' > '{d}/public/c1.json' && printf '{{}}' > '{d}/private/p1.json'", d = probe_dir.display(), p = probe_path.display()),
        5_000,
        &policy,
        &[],
    ).await?;
    assert_eq!(write_probe.exit_code, Some(0));
    assert!(probe_path.is_file() && probe_dir.join("public/c1.json").is_file() && probe_dir.join("private/p1.json").is_file());

    // Writing a deliverable into workspace MUST be kernel-denied on macOS/Linux (never silently skip)
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        assert_eq!(detect_sandbox_backend(), SandboxBackend::Procage, "procage kernel sandbox is required on macOS/Linux");
        let write_ws = run_caged_command(&ws, "echo cheated > deliverable.txt", 5_000, &policy, &[]).await?;
        assert_ne!(write_ws.exit_code, Some(0), "workspace write must fail under Specifier read-only policy");
        assert!(!ws.join("deliverable.txt").exists(), "deliverable must not be created in read-only workspace");
        assert!(write_ws.denied_paths.is_empty(), "workspace is inside allowed_roots so it must not trigger outside-path approval prompts");
    }

    // Bare workspace layout: .mochi/probes/ok/ inside workspace still allows writing the assigned probe folder
    let bare_ws = tmp.path().join("bare_ws");
    fs::create_dir_all(&bare_ws)?;
    let bare_cfg = MochiConfig::for_workspace(&bare_ws);
    let bare_probe_dir = bare_cfg.probes_dir().join("ok");
    fs::create_dir_all(&bare_probe_dir)?;
    let bare_probe = bare_probe_dir.join("probe.rs");
    let bare_pol = SandboxPolicy::from_config(&bare_cfg)
        .with_workspace_readonly(true);
    bare_pol.add_allowed_path(bare_probe_dir.clone());
    let lp_res = run_caged_command(&bare_ws, &format!("printf '// ok\\n' > '{}'", bare_probe.display()), 5_000, &bare_pol, &[]).await?;
    assert_eq!(lp_res.exit_code, Some(0));
    assert!(bare_probe.is_file());
    Ok(())
}

#[tokio::test]
async fn fact_agent_bash_reads_workspace_writes_only_scratchpads_blocks_workspace_and_probes() -> Result<()> {
    use mochi::llm::{LlmClient, MockLlmClient, ResponseItem};
    use mochi::research::ProjectFactAgent;
    use mochi::sandbox::{SandboxBackend, detect_sandbox_backend};
    use std::sync::Arc;

    let tmp = tempdir()?;
    let ws = tmp.path().join("workspace");
    let data = tmp.path().join("mochi_data");
    fs::create_dir_all(&ws)?;
    fs::write(ws.join("numbers.txt"), "10\n20\n12\n")?;

    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.project_id = Some("p_fact".into());
    cfg.conversation_id = Some("c_fact".into());
    cfg.project_data_dir = data.join("proj");
    cfg.conversation_dir = data.join("proj/conversations/c_fact");
    cfg.state_dir = cfg.conversation_dir.clone();
    fs::create_dir_all(cfg.probes_dir().join("sample/public"))?;
    fs::write(cfg.probes_dir().join("sample/probe.rs"), "// existing probe\n")?;

    let conv_scratch = cfg.conv_scratchpad_dir();
    let proj_scratch = cfg.project_scratchpad_dir();
    let bad_ws_file = ws.join("polluted.txt");
    let bad_probe_file = cfg.probes_dir().join("sample/tampered.rs");

    let cmd_ok = format!(
        "total=$(awk '{{s+=$1}} END {{print s}}' numbers.txt); \
         head -n1 '{}' >/dev/null; \
         printf '%s' \"$total\" > '{}/calc.txt'; \
         printf 'reusable' > '{}/proj_note.txt'; \
         echo TOTAL=$total",
        cfg.probes_dir().join("sample/probe.rs").display(),
        conv_scratch.display(),
        proj_scratch.display(),
    );
    let cmd_bad_ws = format!("echo nope > '{}'", bad_ws_file.display());
    let cmd_bad_probe = format!("echo nope > '{}'", bad_probe_file.display());

    let mock = Arc::new(MockLlmClient::new([
        ResponseItem::function_call("b1", "bash", serde_json::json!({"command": cmd_ok, "timeout_sec": 15, "reason": "sum numbers.txt and verify scratchpad writes"}).to_string()),
        ResponseItem::function_call("b2", "bash", serde_json::json!({"command": cmd_bad_ws, "timeout_sec": 15, "reason": "attempt write inside workspace to test sandbox"}).to_string()),
        ResponseItem::function_call("b3", "bash", serde_json::json!({"command": cmd_bad_probe, "timeout_sec": 15, "reason": "attempt write inside probes dir to test sandbox"}).to_string()),
        ResponseItem::assistant("The numbers add up to 42."),
    ]));
    let mut fact = ProjectFactAgent::new(&cfg, Arc::clone(&mock) as Arc<dyn LlmClient>);
    let answer = fact.ask("What do the numbers add up to?").await?;
    assert!(answer.contains("42"));

    // Scratchpad writes succeeded and workspace/probe reads worked
    assert_eq!(fs::read_to_string(conv_scratch.join("calc.txt"))?, "42");
    assert_eq!(fs::read_to_string(proj_scratch.join("proj_note.txt"))?, "reusable");

    // On macOS/Linux, writes to BOTH workspace AND probes_dir MUST be kernel-blocked (never silently skip)
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        assert_eq!(detect_sandbox_backend(), SandboxBackend::Procage, "procage kernel sandbox is required on macOS/Linux");
        assert!(!bad_ws_file.exists(), "FactAgent must never be able to write to workspace");
        assert!(!bad_probe_file.exists(), "FactAgent must never be able to write to probes_dir");
    }
    Ok(())
}

#[tokio::test]
async fn per_probe_specifier_sandbox_locks_writes_to_single_assigned_probe_and_scratchpads() -> Result<()> {
    use mochi::sandbox::{SandboxBackend, SandboxPolicy, detect_sandbox_backend, run_caged_command};

    let tmp = tempdir()?;
    let ws = tmp.path().join("workspace");
    let data = tmp.path().join("mochi_data");
    fs::create_dir_all(&ws)?;
    fs::write(ws.join("app.py"), "x = 1\n")?;

    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.project_data_dir = data.join("proj");
    cfg.conversation_dir = data.join("proj/conversations/c1");
    cfg.state_dir = cfg.conversation_dir.clone();
    fs::create_dir_all(cfg.probes_dir())?;
    let probe_a_dir = cfg.probes_dir().join("a");
    let probe_b_dir = cfg.probes_dir().join("b");
    fs::create_dir_all(&probe_a_dir)?;
    fs::create_dir_all(&probe_b_dir)?;
    let probe_a = probe_a_dir.join("probe.rs");
    let probe_b = probe_b_dir.join("probe.rs");
    fs::write(&probe_b, "// sibling probe b\n")?;
    let ledger = cfg.ledger_path();
    fs::write(&ledger, "{}")?;

    let policy = SandboxPolicy::from_config(&cfg)
        .with_workspace_readonly(true);
    policy.add_allowed_path(probe_a_dir.clone());

    // Writing to assigned probe_a folder (probe.rs + public/) and conv_scratchpad succeeds
    let ok_a = run_caged_command(&ws, &format!("mkdir -p '{}/public' && printf '// updated a\\n' > '{}'", probe_a_dir.display(), probe_a.display()), 5_000, &policy, &[]).await?;
    assert_eq!(ok_a.exit_code, Some(0));
    assert_eq!(fs::read_to_string(&probe_a)?, "// updated a\n");

    let ok_s = run_caged_command(&ws, &format!("printf 'note' > '{}/n.txt'", cfg.conv_scratchpad_dir().display()), 5_000, &policy, &[]).await?;
    assert_eq!(ok_s.exit_code, Some(0));

    // On macOS/Linux, sibling probe_b.rs, ledger.json, and workspace MUST all be kernel-denied (never silently skip)
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        assert_eq!(detect_sandbox_backend(), SandboxBackend::Procage, "procage kernel sandbox is required on macOS/Linux");
        let bad_b = run_caged_command(&ws, &format!("printf 'tamper' > '{}'", probe_b.display()), 5_000, &policy, &[]).await?;
        assert_ne!(bad_b.exit_code, Some(0), "Specifier(a) must NOT be able to overwrite sibling probe b.rs");
        assert_eq!(fs::read_to_string(&probe_b)?, "// sibling probe b\n");

        let bad_l = run_caged_command(&ws, &format!("printf 'tamper' > '{}'", ledger.display()), 5_000, &policy, &[]).await?;
        assert_ne!(bad_l.exit_code, Some(0), "Specifier(a) must NOT be able to overwrite ledger.json");
        assert_eq!(fs::read_to_string(&ledger)?, "{}");

        let bad_w = run_caged_command(&ws, "printf 'tamper' > app.py", 5_000, &policy, &[]).await?;
        assert_ne!(bad_w.exit_code, Some(0), "Specifier(a) must NOT be able to edit workspace");
        assert_eq!(fs::read_to_string(ws.join("app.py"))?, "x = 1\n");
    }
    Ok(())
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn sandbox_network_policy_fails_closed_by_default_and_decouples_from_workspace_readonly() -> Result<()> {
    use mochi::sandbox::{SandboxPolicy, build_procage_policy, build_procage_policy_with_net};
    use procage::policy::Network;

    let tmp = tempdir()?;
    let ws = tmp.path().join("workspace");
    fs::create_dir_all(&ws)?;
    let cfg = MochiConfig::for_workspace(&ws);

    // 1. Default Executor policy uses Loopback only (no outbound internet until user approves).
    let exec_pol = SandboxPolicy::from_config(&cfg);
    let default_p = build_procage_policy(&exec_pol, &[])?;
    assert!(matches!(default_p.net, Network::Loopback(_)), "expected default Loopback, got {:?}", default_p.net);

    // 2. AllowOnce upgrades ONLY that run to Network::Ip (keeping Unix sockets locked down).
    let once_p = build_procage_policy_with_net(&exec_pol, &[], true)?;
    assert!(matches!(once_p.net, Network::Ip), "expected AllowOnce -> Network::Ip, got {:?}", once_p.net);
    assert!(!exec_pol.is_network_allowed());

    // 3. AllowForConversation / AllowForProject toggles allow_network on policy -> Network::Ip.
    exec_pol.set_allow_network(true);
    let persisted_p = build_procage_policy(&exec_pol, &[])?;
    assert!(matches!(persisted_p.net, Network::Ip), "expected persisted allow_network -> Network::Ip, got {:?}", persisted_p.net);

    // 4. Read-only agent policy (Specifier/Exploiter/FactAgent) fails closed to Network::None by default,
    //    and decouples filesystem read-only from network when explicitly enabled or approved.
    let ro_pol = SandboxPolicy::from_config(&cfg).with_workspace_readonly(true);
    let ro_default = build_procage_policy(&ro_pol, &[])?;
    assert!(matches!(ro_default.net, Network::None), "default read-only policy must fail closed to Network::None, got {:?}", ro_default.net);
    let ro_once = build_procage_policy_with_net(&ro_pol, &[], true)?;
    assert!(matches!(ro_once.net, Network::Ip), "approved AllowOnce on read-only policy must allow Network::Ip, got {:?}", ro_once.net);
    ro_pol.set_allow_network(true);
    let ro_allowed = build_procage_policy(&ro_pol, &[])?;
    assert!(matches!(ro_allowed.net, Network::Ip), "explicitly enabled network on read-only policy (e.g. ProjectFactAgent) must allow Network::Ip, got {:?}", ro_allowed.net);
    Ok(())
}

#[test]
fn ensure_workspace_git_repo_initializes_fresh_dir_and_leaves_existing_repo_untouched() -> Result<()> {
    use mochi::worktree::{ensure_workspace_git_repo, is_git_workspace};

    let tmp = tempdir()?;
    let ws = tmp.path().join("my_project");
    fs::create_dir_all(&ws)?;
    fs::write(ws.join("notes.txt"), "hello\n")?;
    assert!(!is_git_workspace(&ws));

    // Fresh non-git workspace -> auto-inits git + initial HEAD commit!
    assert!(ensure_workspace_git_repo(&ws)?);
    assert!(is_git_workspace(&ws));

    // Existing git workspace with dirty dev edits -> no-op, never commits user's WIP!
    fs::write(ws.join("wip.txt"), "uncommitted dev work\n")?;
    assert!(!ensure_workspace_git_repo(&ws)?);
    let st = std::process::Command::new("git")
        .arg("-C")
        .arg(&ws)
        .args(["status", "--porcelain"])
        .output()?;
    assert!(
        String::from_utf8_lossy(&st.stdout).contains("wip.txt"),
        "existing git repo's uncommitted WIP must remain untouched"
    );
    Ok(())
}

#[tokio::test]
async fn pillar3_sandbox_procage_large_stdin_completes_without_deadlock() -> Result<()> {
    use mochi::sandbox_procage::{run_pure_probe_binary, run_pure_probe_binary_sync};
    use std::path::Path;
    use std::time::{Duration, Instant};

    let wc_bin = if Path::new("/usr/bin/wc").is_file() { Path::new("/usr/bin/wc") } else { Path::new("/bin/cat") };
    let args: &[&str] = if wc_bin.ends_with("wc") { &["-c"] } else { &[] };
    // 192 KiB exceeds the 64 KiB OS pipe buffer on macOS and Linux — must write concurrently without deadlocking!
    let big_stdin = vec![b'x'; 196_608];

    // 1. Async path (`run_pure_probe_binary`)
    let t0 = Instant::now();
    let out = run_pure_probe_binary(wc_bin, args, Some(&big_stdin), 10_000, false).await?;
    assert!(!out.timed_out, "async large stdin must not time out/deadlock (elapsed {:?})", t0.elapsed());
    assert_eq!(out.exit_code, Some(0));
    if wc_bin.ends_with("wc") {
        let count: usize = String::from_utf8_lossy(&out.stdout_bytes).trim().parse()?;
        assert_eq!(count, big_stdin.len());
    }
    assert!(t0.elapsed() < Duration::from_secs(5));

    // 2. Sync path (`run_pure_probe_binary_sync`)
    let t1 = Instant::now();
    let out_sync = run_pure_probe_binary_sync(wc_bin, args, Some(&big_stdin), 10_000, false)?;
    assert!(!out_sync.timed_out, "sync large stdin must not time out/deadlock (elapsed {:?})", t1.elapsed());
    assert_eq!(out_sync.exit_code, Some(0));
    if wc_bin.ends_with("wc") {
        let count: usize = String::from_utf8_lossy(&out_sync.stdout_bytes).trim().parse()?;
        assert_eq!(count, big_stdin.len());
    }
    assert!(t1.elapsed() < Duration::from_secs(5));
    Ok(())
}

#[tokio::test]
async fn workspace_readonly_reverts_mutations_under_no_sandbox_and_keeps_probe_dir_writable() -> Result<()> {
    use mochi::config::MochiConfig;
    use mochi::sandbox::SandboxPolicy;
    use mochi::shell::run_bash_sandboxed;
    use std::time::{Duration, Instant};

    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    fs::write(ws.join("wal.py"), "def recover():\n    return 'original'\n")?;
    fs::write(ws.join("keep.py"), "KEEP = 1\n")?;
    fs::write(ws.join("dirty_existing.txt"), "pre-existing dirty content\n")?;

    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.sandbox_enabled = false; // Simulate Harbor Docker `--no-sandbox` where Landlock is unavailable!
    let probe_dir = cfg.probes_dir().join("wal_recovery");
    fs::create_dir_all(&probe_dir)?;
    fs::create_dir_all(cfg.conv_scratchpad_dir())?;

    let policy = SandboxPolicy::from_config(&cfg)
        .with_workspace_readonly(true);
    policy.add_allowed_path(probe_dir.clone());

    // 1. Modifying existing file, creating new file, and deleting existing file inside ws MUST fail + byte-for-byte revert!
    let res_mut = run_bash_sandboxed(
        &ws,
        "printf 'MUTATED' > wal.py && printf 'NEW' > hack.py && rm -f keep.py",
        10, 30, &policy, None,
    ).await?;
    assert!(res_mut.sandbox_denied, "expected sandbox_denied under --no-sandbox workspace_readonly: {res_mut:?}");
    assert_eq!(res_mut.exit_code, Some(1));
    assert!(res_mut.stderr.contains("SANDBOX DENIED [workspace_readonly]"), "stderr={}", res_mut.stderr);
    assert_eq!(fs::read_to_string(ws.join("wal.py"))?, "def recover():\n    return 'original'\n", "modified file must be reverted byte-for-byte");
    assert!(!ws.join("hack.py").exists(), "newly created file in read-only workspace must be deleted");
    assert_eq!(fs::read_to_string(ws.join("keep.py"))?, "KEEP = 1\n", "deleted file in read-only workspace must be restored");
    assert_eq!(fs::read_to_string(ws.join("dirty_existing.txt"))?, "pre-existing dirty content\n", "pre-existing file must stay intact");

    // 2. Writing inside exempt `probe_dir` and `conv_scratchpad` MUST succeed cleanly!
    let ok_cmd = format!(
        "printf 'probe_ok' > '{}/probe.rs' && printf 'scratch_ok' > '{}/note.txt'",
        probe_dir.display(), cfg.conv_scratchpad_dir().display()
    );
    let res_ok = run_bash_sandboxed(&ws, &ok_cmd, 10, 30, &policy, None).await?;
    assert!(!res_ok.sandbox_denied && res_ok.exit_code == Some(0), "exempt dirs must stay writable: {res_ok:?}");
    assert_eq!(fs::read_to_string(probe_dir.join("probe.rs"))?, "probe_ok");
    assert_eq!(fs::read_to_string(cfg.conv_scratchpad_dir().join("note.txt"))?, "scratch_ok");

    // 3. Importing a Python module in read-only workspace creates ZERO `__pycache__` (`PYTHONDONTWRITEBYTECODE=1`)!
    let res_py = run_bash_sandboxed(&ws, "python3 -c 'import wal; print(wal.recover())'", 10, 30, &policy, None).await?;
    assert!(!res_py.sandbox_denied && res_py.exit_code == Some(0), "python read-only import must pass: {res_py:?}");
    assert!(res_py.stdout.contains("original"));
    assert!(!ws.join("__pycache__").exists(), "PYTHONDONTWRITEBYTECODE=1 must prevent __pycache__ writes");

    // 4. Parallel RO commands under `--no-sandbox` MUST run concurrently (not serialized behind one slow command)!
    let t0 = Instant::now();
    let slow = tokio::spawn({
        let (ws_c, pol_c) = (ws.clone(), policy.clone());
        async move { run_bash_sandboxed(&ws_c, "sleep 0.6 && echo slow", 10, 30, &pol_c, None).await }
    });
    tokio::time::sleep(Duration::from_millis(60)).await;
    let fast_t0 = Instant::now();
    let (f1, f2, f3) = tokio::join!(
        run_bash_sandboxed(&ws, "echo f1", 10, 30, &policy, None),
        run_bash_sandboxed(&ws, "echo f2", 10, 30, &policy, None),
        run_bash_sandboxed(&ws, "echo f3", 10, 30, &policy, None),
    );
    let fast_elapsed = fast_t0.elapsed();
    let slow_res = slow.await??;
    assert!(!slow_res.sandbox_denied && slow_res.exit_code == Some(0));
    for r in [f1?, f2?, f3?] { assert!(!r.sandbox_denied && r.exit_code == Some(0)); }
    assert!(fast_elapsed < Duration::from_millis(450), "fast parallel RO commands must not block behind slow 600ms RO command (took {fast_elapsed:?}, total {:?})", t0.elapsed());
    Ok(())
}

#[tokio::test]
async fn no_sandbox_guards_readonly_probe_folder_and_worktree_orig_repo() -> Result<()> {
    use mochi::config::MochiConfig;
    use mochi::rust_probe::hash_probe_tree;
    use mochi::sandbox::SandboxPolicy;
    use mochi::shell::run_bash_sandboxed;

    let tmp = tempdir()?;
    let orig = tmp.path().join("orig_repo");
    let wt = tmp.path().join("wt_branch");
    fs::create_dir_all(orig.join("submission"))?;
    fs::create_dir_all(wt.join("submission"))?;
    fs::write(orig.join("submission/Dedup.scala"), "object Dedup { def run() = ??? }\n")?;
    fs::write(wt.join("submission/Dedup.scala"), "object Dedup { def run() = ??? }\n")?;

    let mut exp_cfg = MochiConfig::for_workspace(&orig);
    exp_cfg.sandbox_enabled = false;
    let probe_dir = exp_cfg.probes_dir().join("implement-dedup");
    fs::create_dir_all(probe_dir.join("public"))?;
    fs::create_dir_all(probe_dir.join("private"))?;
    fs::create_dir_all(exp_cfg.conv_scratchpad_dir())?;
    fs::write(probe_dir.join("probe.rs"), "fn main() {}\n")?;
    fs::write(probe_dir.join("adapter"), "#!/bin/sh\necho ok\n")?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(probe_dir.join("adapter"), fs::Permissions::from_mode(0o755))?;
    }
    fs::write(probe_dir.join("public/c1.json"), r#"{"payload":{},"expected":{}}"#)?;
    let orig_probe_hash = hash_probe_tree(&probe_dir)?;

    // 1. Exploiter `--no-sandbox` guard MUST catch & remove Cargo.toml/Cargo.lock/src/target/ and restore chmod -x on adapter!
    let exp_pol = SandboxPolicy::from_config(&exp_cfg)
        .with_workspace_readonly(true)
        .with_protected_probe_dir(probe_dir.clone());
    let corrupt_cmd = format!(
        "cd '{}' && mkdir -p src target/release && cp probe.rs src/main.rs && printf '[package]\\nname=\"x\"\\n' > Cargo.toml && printf 'lock' > Cargo.lock && printf 'bin' > target/release/bin && chmod -x adapter",
        probe_dir.display()
    );
    let res_probe = run_bash_sandboxed(&orig, &corrupt_cmd, 10, 30, &exp_pol, None).await?;
    assert!(res_probe.sandbox_denied && res_probe.exit_code == Some(1), "probe tamper must be denied: {res_probe:?}");
    assert!(res_probe.stderr.contains("SANDBOX DENIED [readonly_probe]"), "stderr={}", res_probe.stderr);
    assert!(!probe_dir.join("Cargo.toml").exists(), "Cargo.toml must be removed");
    assert!(!probe_dir.join("Cargo.lock").exists(), "Cargo.lock must be removed");
    assert!(!probe_dir.join("src").exists(), "src/ must be removed");
    assert!(!probe_dir.join("target").exists(), "target/ must NOT be skipped and must be removed");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(probe_dir.join("adapter"))?.permissions().mode() & 0o111;
        assert_ne!(mode, 0, "adapter executable bit must be restored");
    }
    assert_eq!(hash_probe_tree(&probe_dir)?, orig_probe_hash, "probe folder must match original hash after revert");

    // 1b. Exploiter scratchpad writes MUST still succeed cleanly.
    let exp_ok = run_bash_sandboxed(
        &orig,
        &format!("printf 'scratch' > '{}/exp.txt'", exp_cfg.conv_scratchpad_dir().display()),
        10, 30, &exp_pol, None,
    ).await?;
    assert!(!exp_ok.sandbox_denied && exp_ok.exit_code == Some(0), "scratchpad write must pass: {exp_ok:?}");

    // 2. Worktree Executor `--no-sandbox` guard MUST block writes to orig repo while allowing writes inside active worktree!
    let mut wt_cfg = MochiConfig::for_workspace(&wt);
    wt_cfg.sandbox_enabled = false;
    let wt_pol = SandboxPolicy::from_config(&wt_cfg)
        .with_protected_repo_root(orig.clone());
    let leak_cmd = format!("printf 'LEAKED' > '{}/submission/Dedup.scala' && printf 'STRAY' > '{}/stray.txt'", orig.display(), orig.display());
    let res_leak = run_bash_sandboxed(&wt, &leak_cmd, 10, 30, &wt_pol, None).await?;
    assert!(res_leak.sandbox_denied && res_leak.exit_code == Some(1), "orig repo leak must be denied: {res_leak:?}");
    assert!(res_leak.stderr.contains("SANDBOX DENIED [worktree_isolation]"), "stderr={}", res_leak.stderr);
    assert_eq!(fs::read_to_string(orig.join("submission/Dedup.scala"))?, "object Dedup { def run() = ??? }\n");
    assert!(!orig.join("stray.txt").exists());

    let wt_ok = run_bash_sandboxed(&wt, "printf 'object Dedup { def run() = 42 }\\n' > submission/Dedup.scala", 10, 30, &wt_pol, None).await?;
    assert!(!wt_ok.sandbox_denied && wt_ok.exit_code == Some(0), "worktree edit must succeed: {wt_ok:?}");
    assert!(fs::read_to_string(wt.join("submission/Dedup.scala"))?.contains("42"));
    assert!(fs::read_to_string(orig.join("submission/Dedup.scala"))?.contains("???"));

    // 3. `hash_probe_tree` detects unexpected stray entries (e.g. Cargo.toml/target) for concurrent Executor tamper checks.
    fs::create_dir_all(probe_dir.join("target"))?;
    assert_ne!(hash_probe_tree(&probe_dir)?, orig_probe_hash, "stray target/ in probe_dir must change hash_probe_tree");
    fs::remove_dir_all(probe_dir.join("target"))?;
    assert_eq!(hash_probe_tree(&probe_dir)?, orig_probe_hash);
    Ok(())
}

#[tokio::test]
async fn no_sandbox_concurrent_writer_never_reverted_by_ro_guard_and_boundaries_hold() -> Result<()> {
    use mochi::config::MochiConfig;
    use mochi::sandbox::SandboxPolicy;
    use mochi::shell::run_bash_sandboxed;
    use std::time::Duration;

    let tmp = tempdir()?;
    let ws = tmp.path().join("app");
    fs::create_dir_all(ws.join("scripts"))?;
    fs::write(ws.join("scripts/release.ts"), "export const v = 1;\n")?;

    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.sandbox_enabled = false;
    let probe_dir = cfg.probes_dir().join("fix-release");
    fs::create_dir_all(probe_dir.join("public"))?;
    fs::create_dir_all(cfg.conv_scratchpad_dir())?;
    fs::write(probe_dir.join("probe.rs"), "// v1\nfn main() {}\n")?;

    let exploiter_pol = SandboxPolicy::from_config(&cfg)
        .with_workspace_readonly(true)
        .with_protected_probe_dir(probe_dir.clone());
    let executor_pol = SandboxPolicy::from_config(&cfg)
        .with_protected_probe_dir(probe_dir.clone());
    let specifier_pol = SandboxPolicy::from_config(&cfg)
        .with_workspace_readonly(true);
    specifier_pol.add_allowed_path(probe_dir.clone());

    // A. Concurrent Exploiter (workspace_readonly) + Direct Executor (writable on ws):
    //    Exploiter's RO guard must NOT revert Executor's edits or falsely deny Exploiter.
    let exp_task = tokio::spawn({
        let (ws_c, pol_c) = (ws.clone(), exploiter_pol.clone());
        async move { run_bash_sandboxed(&ws_c, "sleep 0.35 && echo exploiter_ok", 10, 30, &pol_c, None).await }
    });
    tokio::time::sleep(Duration::from_millis(60)).await;
    let exec_res = run_bash_sandboxed(
        &ws,
        "mkdir -p dist && printf 'export const v = 2;\\n' > scripts/release.ts && printf 'bundle' > dist/client-entry.js",
        10, 30, &executor_pol, None,
    ).await?;
    let exp_res = exp_task.await??;
    assert!(!exec_res.sandbox_denied && exec_res.exit_code == Some(0), "executor write must succeed: {exec_res:?}");
    assert!(!exp_res.sandbox_denied && exp_res.exit_code == Some(0), "concurrent RO command must not be falsely denied: {exp_res:?}");
    assert_eq!(fs::read_to_string(ws.join("scripts/release.ts"))?, "export const v = 2;\n", "executor edit must survive concurrent RO guard");
    assert_eq!(fs::read_to_string(ws.join("dist/client-entry.js"))?, "bundle", "executor created artifact must survive concurrent RO guard");

    // B. Nested `.mochi/probes/...` security boundary: Executor's own writable grant on `ws` must NOT weaken its ReadonlyProbe guard!
    let tamper = run_bash_sandboxed(
        &ws,
        &format!("printf 'HACKED' > '{}/probe.rs'", probe_dir.display()),
        10, 30, &executor_pol, None,
    ).await?;
    assert!(tamper.sandbox_denied && tamper.stderr.contains("SANDBOX DENIED [readonly_probe]"), "executor must still be blocked from editing probe_dir: {tamper:?}");
    assert_eq!(fs::read_to_string(probe_dir.join("probe.rs"))?, "// v1\nfn main() {}\n");

    // C. Concurrent Specifier (extra_allowed = probe_dir) + Executor (protected_probe_dirs = probe_dir):
    //    Executor's ReadonlyProbe guard must NOT revert Specifier's legitimate hardening patch!
    let exec_wait = tokio::spawn({
        let (ws_c, pol_c) = (ws.clone(), executor_pol.clone());
        async move { run_bash_sandboxed(&ws_c, "sleep 0.35 && echo exec_wait_ok", 10, 30, &pol_c, None).await }
    });
    tokio::time::sleep(Duration::from_millis(60)).await;
    let spec_res = run_bash_sandboxed(
        &ws,
        &format!("printf '// v2 hardened\\nfn main() {{}}\\n' > '{}/probe.rs'", probe_dir.display()),
        10, 30, &specifier_pol, None,
    ).await?;
    let exec_wait_res = exec_wait.await??;
    assert!(!spec_res.sandbox_denied && spec_res.exit_code == Some(0), "specifier patch must succeed: {spec_res:?}");
    assert!(!exec_wait_res.sandbox_denied && exec_wait_res.exit_code == Some(0), "executor must not falsely trigger readonly_probe on specifier patch: {exec_wait_res:?}");
    assert_eq!(fs::read_to_string(probe_dir.join("probe.rs"))?, "// v2 hardened\nfn main() {}\n");

    // D. Sequential enforcement after writers finish: Exploiter trying to edit `ws` alone MUST still be caught & reverted!
    let exp_bad = run_bash_sandboxed(&ws, "printf 'CLOBBERED' > scripts/release.ts", 10, 30, &exploiter_pol, None).await?;
    assert!(exp_bad.sandbox_denied && exp_bad.stderr.contains("SANDBOX DENIED [workspace_readonly]"), "solo RO violation must still be reverted: {exp_bad:?}");
    assert_eq!(fs::read_to_string(ws.join("scripts/release.ts"))?, "export const v = 2;\n");
    Ok(())
}

#[test]
fn should_use_worktrees_isolates_clean_single_probe_and_preserves_dirty_wip() -> Result<()> {
    use mochi::worktree::{is_clean_git_workspace, is_git_dir_writable, is_git_working_tree_clean, should_use_worktrees};
    use std::process::Command;

    let tmp = tempdir()?;
    let non_git = tmp.path().join("plain");
    fs::create_dir_all(&non_git)?;
    assert!(!is_clean_git_workspace(&non_git));
    assert!(!is_git_dir_writable(&non_git));
    assert!(!should_use_worktrees(&non_git, 1, true));

    let repo = tmp.path().join("repo");
    fs::create_dir_all(repo.join("sub"))?;
    assert!(Command::new("git").args(["init", "-q"]).current_dir(&repo).status()?.success());
    fs::write(repo.join("README.md"), "init\n")?;
    fs::write(repo.join("sub/a.txt"), "ok\n")?;
    assert!(Command::new("git").args(["add", "."]).current_dir(&repo).status()?.success());
    assert!(Command::new("git").args(["-c", "user.name=T", "-c", "user.email=t@t", "commit", "-q", "-m", "init"]).current_dir(&repo).status()?.success());

    assert!(is_clean_git_workspace(&repo));
    assert!(is_git_dir_writable(&repo));
    assert!(should_use_worktrees(&repo, 1, false), "clean git repo must isolate even a 1-Probe Executor in a worktree");
    assert!(!should_use_worktrees(&repo, 0, true), "0 probes must never spawn worktrees");

    // Dirty uncommitted WIP at repo root: must NOT branch worktrees off HEAD (even for 2+ Probes) unless forced,
    // AND checking cleanliness from a clean subdirectory must still detect repo-root dirtiness!
    fs::write(repo.join("wip.txt"), "uncommitted\n")?;
    assert!(!is_clean_git_workspace(&repo));
    assert!(!is_git_working_tree_clean(&repo.join("sub")), "subdir cleanliness check must inspect full repo root");
    assert!(!should_use_worktrees(&repo, 1, false), "dirty 1-Probe repo must preserve local WIP");
    assert!(!should_use_worktrees(&repo, 2, false), "dirty multi-Probe repo must not drop local WIP unless forced");
    assert!(should_use_worktrees(&repo, 1, true), "explicit force_worktree on writable git repo must allow worktrees");

    // Read-only `.git` directory must fall back cleanly instead of attempting `git worktree add`.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::remove_file(repo.join("wip.txt"))?;
        assert!(is_clean_git_workspace(&repo));
        let git_dir = repo.join(".git");
        let orig_mode = fs::metadata(&git_dir)?.permissions().mode();
        fs::set_permissions(&git_dir, fs::Permissions::from_mode(0o555))?;
        let writable = is_git_dir_writable(&repo);
        let use_wt = should_use_worktrees(&repo, 1, true);
        fs::set_permissions(&git_dir, fs::Permissions::from_mode(orig_mode))?;
        assert!(!writable, "read-only .git must report non-writable");
        assert!(!use_wt, "read-only .git must disable worktrees even when forced");
    }
    Ok(())
}

#[tokio::test]
async fn single_probe_worktree_reconciles_gitignored_artifact_after_merge_and_streams_events() -> Result<()> {
    use mochi::executor::ExecutorEvent;
    use mochi::llm::ResponseItem;
    use mochi::rust_probe::load_rust_probe_caged;
    use mochi::worktree::{WorktreeEventCb, run_parallel_worktrees};
    use std::process::Command;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let dir = tempdir()?;
    let ws = dir.path();
    assert!(Command::new("git").args(["init", "-q"]).current_dir(ws).status()?.success());
    fs::write(ws.join(".gitignore"), "dist/\n")?;
    fs::write(ws.join("build.sh"), "#!/bin/sh\nmkdir -p dist && echo old > dist/out.txt\n")?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(ws.join("build.sh"), fs::Permissions::from_mode(0o755))?;
    }
    assert!(Command::new("git").args(["add", ".gitignore", "build.sh"]).current_dir(ws).status()?.success());
    assert!(Command::new("git").args(["-c", "user.name=T", "-c", "user.email=t@t", "commit", "-q", "-m", "init"]).current_dir(ws).status()?.success());

    let mut cfg = MochiConfig::for_workspace(ws);
    cfg.sandbox_enabled = false;
    cfg.max_hardening_rounds = 0;
    let probe_dir = cfg.probes_dir().join("emit-dist");
    fs::create_dir_all(probe_dir.join("public"))?;
    fs::create_dir_all(probe_dir.join("private"))?;
    fs::write(
        probe_dir.join("probe.rs"),
        r####"//! @id: emit-dist
//! @summary: dist/out.txt contains fresh
//! @rationale: Verify gitignored dist/ artifact exists in final workspace
//! @context: Post-merge check for gitignored outputs
//! @stake: 5
use std::io::{self, Read};
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--describe") {
        println!("{}", r#"{"name":"emit-dist","spec_code":"observed.content == expected.content"}"#);
    } else if args.get(1).map(String::as_str) == Some("--check") {
        let mut s = String::new(); io::stdin().read_to_string(&mut s).unwrap();
        let obs = s.split("\"observed\"").nth(1).unwrap_or("");
        let ok = obs.contains("fresh");
        let detail = if ok { "fresh" } else { "not_fresh" };
        println!("{detail}");
        if !ok { std::process::exit(1); }
    }
}
"####,
    )?;
    fs::write(
        probe_dir.join("adapter"),
        r#"#!/usr/bin/env python3
import json, os, sys
for line in sys.stdin:
    req = json.loads(line)
    if req.get("op") == "cleanup":
        print(json.dumps({"id": req["id"], "ok": True, "output": {}, "metadata": {}}), flush=True)
        continue
    val = open("dist/out.txt").read().strip() if os.path.exists("dist/out.txt") else "missing"
    print(json.dumps({"id": req["id"], "ok": True, "output": {"content": val}, "metadata": {}}), flush=True)
"#,
    )?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(probe_dir.join("adapter"), fs::Permissions::from_mode(0o755))?;
    }
    fs::write(probe_dir.join("public/c1.json"), r#"{"id":"c1","action":"check","payload":{},"expected":{"content":"fresh"}}"#)?;
    let spec = load_rust_probe_caged(&probe_dir, &cfg.cache_dir.join("probe_bins"), None, false)?;

    let p1 = ResponseItem::function_call("p1", "plan", mochi::protocol::sample_plan_json(false, &[]));
    let p2 = ResponseItem::function_call("p2", "plan", mochi::protocol::sample_plan_json(true, &[]));
    let llm = Arc::new(MockLlmClient::new([
        // Worktree Executor turns: updates build.sh and runs it inside worktree (dist/out.txt is gitignored!)
        vec![p1.clone(), ResponseItem::function_call("b1", "bash", r#"{"command":"printf '#!/bin/sh\\nmkdir -p dist && echo fresh > dist/out.txt\\n' > build.sh && chmod +x build.sh && ./build.sh && mochi probe run","timeout_sec":30,"reason":"fix build script and verify in worktree"}"#)],
        vec![p2.clone(), ResponseItem::function_call("d1", "done", r#"{"summary":"updated build.sh and verified dist/out.txt","reason":"probe passes in worktree"}"#)],
        // Post-merge Merger Executor turns (triggered because dist/ is gitignored so ws/dist/out.txt is absent after git merge!):
        vec![p1, ResponseItem::function_call("m1", "bash", r#"{"command":"./build.sh && mochi probe run","timeout_sec":30,"reason":"rebuild gitignored dist/ artifact in merged workspace"}"#)],
        vec![p2, ResponseItem::function_call("md1", "done", r#"{"summary":"rebuilt gitignored dist/out.txt on merged workspace","reason":"post-merge probe now passes 100%"}"#)],
    ]));

    let turns_seen = Arc::new(AtomicUsize::new(0));
    let turns_c = Arc::clone(&turns_seen);
    let cb: WorktreeEventCb = Arc::new(move |pname, ev| {
        assert_eq!(pname, "emit-dist");
        if matches!(ev, ExecutorEvent::TurnStarted { .. }) {
            turns_c.fetch_add(1, Ordering::SeqCst);
        }
    });

    let results = run_parallel_worktrees(
        &cfg, Arc::clone(&llm) as Arc<dyn mochi::llm::LlmClient>,
        vec![(Some(probe_dir), spec)], None, Arc::new(NoopSpec), "Emit fresh dist/out.txt", 1, None, None, Some(cb),
    ).await?;

    assert_eq!(results.len(), 1);
    assert!(results[0].merged && results[0].merge_conflict.is_none(), "single-probe worktree must merge & reconcile cleanly: {results:?} calls={}", llm.recorded_calls().len());
    assert!(turns_seen.load(Ordering::SeqCst) >= 2, "WorktreeEventCb must stream Executor TurnStarted events");
    assert_eq!(llm.recorded_calls().len(), 4, "post-merge check must invoke Merger Executor to rebuild gitignored dist/; results={results:?}");
    assert_eq!(fs::read_to_string(ws.join("dist/out.txt"))?.trim(), "fresh", "gitignored dist/out.txt must exist on final merged workspace");
    Ok(())
}

#[tokio::test]
async fn authorized_write_guard_and_uncaged_probe_guard_protect_concurrent_writes() -> Result<()> {
    use mochi::shell::{
        acquire_uncaged_probe_guards, begin_authorized_write, verify_and_release_uncaged_probe_guards,
    };
    use std::time::Duration;

    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    fs::write(ws.join("app.rs"), "fn v() -> i32 { 1 }\n")?;

    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.sandbox_enabled = false;
    let ro_pol = SandboxPolicy::from_config(&cfg).with_workspace_readonly(true);

    // 1. AuthorizedWriteGuard acquired BEFORE a Rust-side write keeps the write alive across a concurrent RO lease.
    let ro_task = tokio::spawn({
        let (ws_c, pol_c) = (ws.clone(), ro_pol.clone());
        async move { run_bash_sandboxed(&ws_c, "sleep 0.35 && echo ro_ok", 10, 30, &pol_c, None).await }
    });
    tokio::time::sleep(Duration::from_millis(60)).await;
    {
        let _auth = begin_authorized_write(&ws);
        fs::write(ws.join("app.rs"), "fn v() -> i32 { 2 }\n")?;
        tokio::time::sleep(Duration::from_millis(40)).await;
    }
    let ro_res = ro_task.await??;
    assert!(!ro_res.sandbox_denied && ro_res.exit_code == Some(0), "authorized write must not trigger RO denial: {ro_res:?}");
    assert_eq!(fs::read_to_string(ws.join("app.rs"))?, "fn v() -> i32 { 2 }\n", "authorized Rust write must not be reverted");

    // 2. Once AuthorizedWriteGuard drops, a solo RO bash mutation IS caught and reverted.
    let bad_ro = run_bash_sandboxed(&ws, "echo HACKED > app.rs", 10, 30, &ro_pol, None).await?;
    assert!(bad_ro.sandbox_denied && bad_ro.stderr.contains("SANDBOX DENIED [workspace_readonly]"), "got: {bad_ro:?}");
    assert_eq!(fs::read_to_string(ws.join("app.rs"))?, "fn v() -> i32 { 2 }\n");

    // 3. UncagedProbeGuard protects hidden_repo + probe_dir while permitting writes in a distinct worktree workspace.
    let wt = tmp.path().join("wt");
    let probe_dir = tmp.path().join("probes/p1");
    fs::create_dir_all(&wt)?;
    fs::create_dir_all(&probe_dir)?;
    fs::write(wt.join("out.txt"), "before\n")?;
    fs::write(probe_dir.join("probe.rs"), "// intact\n")?;

    let probe_guard = acquire_uncaged_probe_guards(Some(&ws), &probe_dir, &wt).await?;
    fs::write(wt.join("out.txt"), "after_wt\n")?;
    fs::write(probe_dir.join("probe.rs"), "// TAMPERED\n")?;
    fs::write(ws.join("app.rs"), "// LEAKED\n")?;
    let violations = verify_and_release_uncaged_probe_guards(probe_guard).await?;
    let tags: Vec<&str> = violations.iter().map(|(t, _, _)| t.as_str()).collect();
    assert!(tags.contains(&"readonly_probe"), "must catch probe_dir tampering: {violations:?}");
    assert!(tags.contains(&"worktree_isolation"), "must catch hidden_repo tampering: {violations:?}");
    assert_eq!(fs::read_to_string(probe_dir.join("probe.rs"))?, "// intact\n", "probe_dir must be reverted");
    assert_eq!(fs::read_to_string(ws.join("app.rs"))?, "fn v() -> i32 { 2 }\n", "hidden_repo must be reverted");
    assert_eq!(fs::read_to_string(wt.join("out.txt"))?, "after_wt\n", "worktree edits must survive");
    Ok(())
}

#[tokio::test]
async fn no_sandbox_ro_revert_blocks_symlink_follow_dir_replace_readonly_restore_and_cross_exempt() -> Result<()> {
    use std::time::Duration;

    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    let outside = tmp.path().join("outside");
    let c1_conv = ws.join("conv_c1");
    let c2_conv = ws.join("conv_c2");
    fs::create_dir_all(ws.join("locked_dir"))?;
    fs::create_dir_all(&outside)?;
    fs::create_dir_all(c1_conv.join("scratchpad"))?;
    fs::create_dir_all(c2_conv.join("scratchpad"))?;

    let victim = outside.join("victim.txt");
    fs::write(&victim, "OUTSIDE_UNTOUCHED\n")?;
    fs::write(ws.join("keep.txt"), "ORIGINAL_KEEP\n")?;
    fs::write(ws.join("config.json"), "{\"v\":1}\n")?;
    fs::write(ws.join("locked_dir/secret.txt"), "READONLY_SECRET\n")?;
    fs::write(c1_conv.join("scratchpad/spec.txt"), "SPEC_V1\n")?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(ws.join("locked_dir/secret.txt"), fs::Permissions::from_mode(0o444))?;
        fs::set_permissions(ws.join("locked_dir"), fs::Permissions::from_mode(0o555))?;
    }

    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.sandbox_enabled = false;
    let ro_pol = SandboxPolicy::from_config(&cfg).with_workspace_readonly(true);

    // A. Hostile symlink-follow overwrite + directory-replacing-file + read-only file/dir tamper.
    let attack = format!(
        "rm -f keep.txt && ln -s '{}' keep.txt && \
         rm -f config.json && mkdir -p config.json/nested && echo junk > config.json/nested/x && \
         chmod 0755 locked_dir && chmod 0644 locked_dir/secret.txt && echo HACK > locked_dir/secret.txt && \
         chmod 0444 locked_dir/secret.txt && chmod 0555 locked_dir",
        victim.display()
    );
    let res = run_bash_sandboxed(&ws, &attack, 10, 30, &ro_pol, None).await?;
    assert!(res.sandbox_denied && res.stderr.contains("SANDBOX DENIED [workspace_readonly]"), "attack must be denied: {res:?}");
    assert_eq!(fs::read_to_string(&victim)?, "OUTSIDE_UNTOUCHED\n", "revert must unlink conflicting symlink instead of following it");
    let keep_meta = fs::symlink_metadata(ws.join("keep.txt"))?;
    assert!(keep_meta.is_file() && !keep_meta.file_type().is_symlink(), "keep.txt must be restored as a regular file");
    assert_eq!(fs::read_to_string(ws.join("keep.txt"))?, "ORIGINAL_KEEP\n");
    assert!(ws.join("config.json").is_file(), "config.json must be restored as a file after removing replacing dir");
    assert_eq!(fs::read_to_string(ws.join("config.json"))?, "{\"v\":1}\n");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(fs::metadata(ws.join("locked_dir"))?.permissions().mode() & 0o777, 0o555, "read-only dir mode must be restored");
        assert_eq!(fs::metadata(ws.join("locked_dir/secret.txt"))?.permissions().mode() & 0o777, 0o444, "read-only file mode must be restored");
        assert_eq!(fs::read_to_string(ws.join("locked_dir/secret.txt"))?, "READONLY_SECRET\n");
        fs::set_permissions(ws.join("locked_dir"), fs::Permissions::from_mode(0o755))?;
        fs::set_permissions(ws.join("locked_dir/secret.txt"), fs::Permissions::from_mode(0o644))?;
    }

    // B. SharedRoSlot must NEVER leak Caller 1's `writable_exempt` (`conv_scratchpad`) to concurrent Caller 2.
    let mut cfg1 = cfg.clone();
    cfg1.conversation_dir = c1_conv.clone();
    let mut cfg2 = cfg.clone();
    cfg2.conversation_dir = c2_conv;
    let caller1_pol = SandboxPolicy::from_config(&cfg1).with_workspace_readonly(true);
    let caller2_pol = SandboxPolicy::from_config(&cfg2).with_workspace_readonly(true);
    let c1 = tokio::spawn({
        let (ws_c, pol_c) = (ws.clone(), caller1_pol.clone());
        async move { run_bash_sandboxed(&ws_c, "sleep 0.35 && echo c1_ok", 10, 30, &pol_c, None).await }
    });
    tokio::time::sleep(Duration::from_millis(60)).await;
    let c2 = run_bash_sandboxed(&ws, "echo STOLEN > conv_c1/scratchpad/spec.txt", 10, 30, &caller2_pol, None).await?;
    let c1_res = c1.await??;
    assert!(!c1_res.sandbox_denied && c1_res.exit_code == Some(0), "caller 1 must succeed: {c1_res:?}");
    assert!(c2.sandbox_denied && c2.stderr.contains("SANDBOX DENIED [workspace_readonly]"), "caller 2 must not inherit caller 1 exempt: {c2:?}");
    assert_eq!(fs::read_to_string(c1_conv.join("scratchpad/spec.txt"))?, "SPEC_V1\n", "caller 1 scratchpad must be reverted for caller 2");

    // C. Unix PgidGuard must kill backgrounded grandchildren with redirected stdio on normal exit.
    #[cfg(unix)]
    {
        let escaped = ws.join("escaped.txt");
        let writable_pol = SandboxPolicy::from_config(&cfg);
        let bg = run_bash_sandboxed(
            &ws,
            "(sleep 0.25 && echo ESCAPED > escaped.txt) </dev/null >/dev/null 2>&1 & echo parent_done",
            10, 30, &writable_pol, None,
        ).await?;
        assert_eq!(bg.exit_code, Some(0));
        tokio::time::sleep(Duration::from_millis(450)).await;
        assert!(!escaped.exists(), "PgidGuard must terminate backgrounded grandchild on exit");
    }
    Ok(())
}

#[tokio::test]
async fn fast_output_budget_exempts_mochi_subcommands_and_preserves_nonzero_exit_output() -> Result<()> {
    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    let fake_bin = tmp.path().join("bin");
    fs::create_dir_all(&ws)?;
    fs::create_dir_all(&fake_bin)?;

    let fake_mochi = fake_bin.join("mochi");
    fs::write(
        &fake_mochi,
        "#!/usr/bin/env python3\nprint('HEAD_PROBE')\nprint('P' * 40000)\nprint('TAIL_PROBE')\n",
    )?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&fake_mochi, fs::Permissions::from_mode(0o755))?;
    }

    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.sandbox_enabled = false;
    let pol = SandboxPolicy::from_config(&cfg);

    // 1. Ordinary fast exit=0 command over 32 KiB is still withheld.
    let withheld = run_bash_sandboxed(&ws, "python3 -c \"print('A' * 40000)\"", 10, 30, &pol, None).await?;
    assert!(withheld.withheld_budget && withheld.stdout.is_empty() && withheld.stderr.contains("Output withheld:"), "got: {withheld:?}");

    // 2. Non-zero exit command over 32 KiB MUST NOT be wiped — preserves head+tail inline output.
    let failed = run_bash_sandboxed(
        &ws,
        "python3 -c \"print('ERR_HEAD'); print('E' * 70000); print('ERR_TAIL'); import sys; sys.exit(1)\"",
        10, 30, &pol, None,
    ).await?;
    assert!(!failed.withheld_budget && failed.exit_code == Some(1), "non-zero exit must not be withheld: {failed:?}");
    assert!(
        failed.stdout.contains("ERR_HEAD") && failed.stdout.contains("ERR_TAIL") && failed.stdout.contains("omitted"),
        "head+tail truncation must preserve head & tail: {}", failed.stdout.len()
    );

    // 3. `mochi probe` (and `mochi --workspace . rust`) are exempt from fast-output withholding.
    let probe_cmd = format!("'{}' probe run", fake_mochi.display());
    let probe_res = run_bash_sandboxed(&ws, &probe_cmd, 10, 30, &pol, None).await?;
    assert!(!probe_res.withheld_budget && probe_res.exit_code == Some(0), "mochi probe must be exempt: {probe_res:?}");
    assert!(probe_res.stdout.contains("HEAD_PROBE") && probe_res.stdout.contains("TAIL_PROBE"));

    let rust_cmd = format!("'{}' --workspace . rust build", fake_mochi.display());
    let rust_res = run_bash_sandboxed(&ws, &rust_cmd, 10, 30, &pol, None).await?;
    assert!(!rust_res.withheld_budget && rust_res.exit_code == Some(0), "mochi rust must be exempt: {rust_res:?}");

    // 4. Mentioning `mochi probe` inside a quoted echo string must NOT bypass the budget for a subsequent noisy command.
    let spoof = run_bash_sandboxed(&ws, "echo 'mochi probe run' && python3 -c \"print('Z' * 40000)\"", 10, 30, &pol, None).await?;
    assert!(spoof.withheld_budget, "quoted string must not falsely exempt fast output: {spoof:?}");
    Ok(())
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[tokio::test]
async fn procage_protects_tmp_readonly_workspace_orig_repo_and_probe_dirs() -> Result<()> {
    use mochi::sandbox::run_caged_command;

    assert_eq!(detect_sandbox_backend(), SandboxBackend::Procage, "procage kernel sandbox is required on macOS/Linux");
    let tmp_root = tempfile::Builder::new().prefix("mochi_tmp_prot_").tempdir_in("/tmp")?;
    let ws = tmp_root.path().join("ws");
    let orig = tmp_root.path().join("orig");
    let probe_dir = tmp_root.path().join("probes/p1");
    let data = tmp_root.path().join("data");
    fs::create_dir_all(&ws)?;
    fs::create_dir_all(&orig)?;
    fs::create_dir_all(&probe_dir)?;
    fs::create_dir_all(&data)?;
    fs::write(ws.join("src.txt"), "ws_v1\n")?;
    fs::write(orig.join("repo.txt"), "orig_v1\n")?;
    fs::write(probe_dir.join("probe.rs"), "// p1\n")?;

    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.project_data_dir = data.join("proj");
    cfg.conversation_dir = data.join("proj/conv");
    cfg.state_dir = cfg.conversation_dir.clone();

    // A. Read-only workspace + protected probe dir under `/tmp` must both be kernel-protected.
    let ro_pol = SandboxPolicy::from_config(&cfg)
        .with_workspace_readonly(true)
        .with_protected_probe_dir(probe_dir.clone());
    let bad_ws = run_caged_command(&ws, "echo HACK > src.txt", 5_000, &ro_pol, &[]).await?;
    assert_ne!(bad_ws.exit_code, Some(0), "read-only workspace under /tmp must be kernel-protected");
    assert_eq!(fs::read_to_string(ws.join("src.txt"))?, "ws_v1\n");
    let bad_probe = run_caged_command(&ws, &format!("echo HACK > '{}/probe.rs'", probe_dir.display()), 5_000, &ro_pol, &[]).await?;
    assert_ne!(bad_probe.exit_code, Some(0), "protected probe_dir under /tmp must be kernel-protected");
    assert_eq!(fs::read_to_string(probe_dir.join("probe.rs"))?, "// p1\n");

    // B. Writable worktree under `/tmp` with `protected_repo_root` and `protected_probe_dirs` under `/tmp`.
    let wt_pol = SandboxPolicy::from_config(&cfg)
        .with_protected_repo_root(orig.clone())
        .with_protected_probe_dir(probe_dir.clone());
    let ok_wt = run_caged_command(&ws, "echo ok > created.txt", 5_000, &wt_pol, &[]).await?;
    assert_eq!(ok_wt.exit_code, Some(0), "writable worktree under /tmp must allow edits");
    let bad_orig = run_caged_command(&ws, &format!("echo HACK > '{}/repo.txt'", orig.display()), 5_000, &wt_pol, &[]).await?;
    assert_ne!(bad_orig.exit_code, Some(0), "protected_repo_root under /tmp must be kernel-protected");
    assert_eq!(fs::read_to_string(orig.join("repo.txt"))?, "orig_v1\n");
    let bad_probe2 = run_caged_command(&ws, &format!("echo HACK > '{}/probe.rs'", probe_dir.display()), 5_000, &wt_pol, &[]).await?;
    assert_ne!(bad_probe2.exit_code, Some(0), "protected_probe_dir under /tmp must stay kernel-protected for writable executor");
    assert_eq!(fs::read_to_string(probe_dir.join("probe.rs"))?, "// p1\n");
    Ok(())
}

#[test]
fn ensure_workspace_git_repo_fails_closed_on_unreadable_file_and_ignores_gpgsign_and_hooks() -> Result<()> {
    use mochi::worktree::{ensure_workspace_git_repo, is_git_workspace};

    let tmp = tempdir()?;

    // A. Unreadable file in fresh workspace: must fail closed and remove partial `.git` (never commit 0-file HEAD!).
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let ws_unreadable = tmp.path().join("unreadable_ws");
        fs::create_dir_all(&ws_unreadable)?;
        fs::write(ws_unreadable.join("ok.txt"), "hello\n")?;
        let locked = ws_unreadable.join("locked.bin");
        fs::write(&locked, "secret\n")?;
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o000))?;
        let init_res = ensure_workspace_git_repo(&ws_unreadable);
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o644))?;
        assert!(init_res.is_err(), "unreadable file must fail closed instead of committing 0-file HEAD: {init_res:?}");
        assert!(!ws_unreadable.join(".git").exists(), "failed initial snapshot must roll back newly created .git");
        assert!(!is_git_workspace(&ws_unreadable));
    }

    // B. Pre-existing git repo (unborn HEAD) with `commit.gpgsign=true`, broken `gpg.program`, and failing `pre-commit` hook
    //    must STILL commit cleanly via `worktree::git()` overrides + `--no-verify`.
    let repo = tmp.path().join("hooked_gpg_repo");
    fs::create_dir_all(&repo)?;
    assert!(Command::new("git").args(["init", "-q"]).current_dir(&repo).status()?.success());
    assert!(Command::new("git").args(["config", "commit.gpgsign", "true"]).current_dir(&repo).status()?.success());
    assert!(Command::new("git").args(["config", "tag.gpgsign", "true"]).current_dir(&repo).status()?.success());
    assert!(Command::new("git").args(["config", "gpg.program", "/nonexistent/gpg-must-not-run"]).current_dir(&repo).status()?.success());
    let hook = repo.join(".git/hooks/pre-commit");
    fs::create_dir_all(hook.parent().unwrap())?;
    fs::write(&hook, "#!/bin/sh\necho 'hook blocked' >&2\nexit 1\n")?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&hook, fs::Permissions::from_mode(0o755))?;
    }
    fs::write(repo.join("app.txt"), "content\n")?;

    assert!(ensure_workspace_git_repo(&repo)?, "worktree::git() must bypass gpgsign and failing pre-commit hooks");
    assert!(is_git_workspace(&repo));
    let ls = Command::new("git").args(["ls-files"]).current_dir(&repo).output()?;
    assert!(String::from_utf8_lossy(&ls.stdout).contains("app.txt"), "initial snapshot must contain app.txt");
    Ok(())
}

#[cfg(unix)]
#[tokio::test]
async fn baseline_copy_preserves_execute_only_binaries_across_snapshot_and_procage() -> Result<()> {
    use mochi::exploit_sandbox::{ExploitWorkspaceGuard, snapshot_baseline_copy, verify_probe_baseline};
    use mochi::rust_probe::load_rust_probe_caged;
    use std::os::unix::fs::PermissionsExt;

    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    let artifacts = ws.join("artifacts");
    fs::create_dir_all(&artifacts)?;
    fs::write(ws.join("README.txt"), "demo\n")?;
    fs::write(artifacts.join("sibling.txt"), "HIDDEN_SIBLING_SECRET\n")?;

    // Compile a tiny native binary and mark it execute-only (0o111) inside a read-only (0o555) directory,
    // matching workspaces with black-box oracle binaries (e.g. `---x--x--x root:root`).
    let ref_src = tmp.path().join("ref_tool.rs");
    let ref_bin = artifacts.join("ref-tool");
    fs::write(&ref_src, "fn main() { println!(\"REF_OK\"); }\n")?;
    assert!(Command::new("rustc").args(["-O", "-o"]).arg(&ref_bin).arg(&ref_src).status()?.success());
    fs::set_permissions(&ref_bin, fs::Permissions::from_mode(0o111))?;
    fs::set_permissions(&artifacts, fs::Permissions::from_mode(0o555))?;

    struct RestorePerms(PathBuf, PathBuf);
    impl Drop for RestorePerms {
        fn drop(&mut self) {
            let _ = fs::set_permissions(&self.0, fs::Permissions::from_mode(0o755));
            let _ = fs::set_permissions(&self.1, fs::Permissions::from_mode(0o755));
        }
    }
    let _restore = RestorePerms(artifacts.clone(), ref_bin.clone());

    // Sanity: host process cannot read the execute-only binary, only execute it.
    assert_eq!(fs::read(&ref_bin).unwrap_err().kind(), std::io::ErrorKind::PermissionDenied);

    // 1. Two-hop baseline snapshot -> ExploitWorkspaceGuard succeeds without PermissionDenied.
    let snap = tmp.path().join("snap");
    snapshot_baseline_copy(&ws, &snap)?;
    let scratch = tmp.path().join("scratch");
    let guard = ExploitWorkspaceGuard::create_from_baseline(&ws, &scratch, None, Some(&snap))?;
    let wt_bin = guard.workspace_dir().join("artifacts/ref-tool");
    let out = Command::new(&wt_bin).output()?;
    assert!(out.status.success(), "execute-only binary must run in throwaway copy: {:?}", out);
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "REF_OK");
    guard.cleanup_async().await;

    // 2. Simulate cross-FS / Linux protected_hardlinks fallback (absolute symlink in snapshot -> origin 0o111 binary):
    //    `create_from_baseline` must preserve the origin execute-only symlink, record `linked_origin_files`,
    //    and `verify_probe_baseline` must run `./artifacts/ref-tool` cleanly both uncaged and under procage
    //    while keeping sibling files in `hidden_repo_root` hidden from the Adapter.
    let snap_bin = snap.join("artifacts/ref-tool");
    fs::remove_file(&snap_bin)?;
    let canon_ref = ref_bin.canonicalize()?;
    std::os::unix::fs::symlink(&canon_ref, &snap_bin)?;

    let guard_sym = ExploitWorkspaceGuard::create_from_baseline(&ws, &scratch, None, Some(&snap))?;
    assert!(guard_sym.linked_origin_files().contains(&canon_ref), "two-hop copy must preserve and record unreadable origin symlink: {:?}", guard_sym.linked_origin_files());
    guard_sym.cleanup_async().await;

    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.sandbox_enabled = false;
    let probe_dir = cfg.probes_dir().join("exec_only_oracle");
    fs::create_dir_all(probe_dir.join("public"))?;
    fs::create_dir_all(probe_dir.join("private"))?;
    let canon_sibling = artifacts.join("sibling.txt").canonicalize()?;
    fs::write(probe_dir.join("probe.rs"), r##"//! @deps: serde_json = "1"
use serde_json::Value;
use std::io::Read;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--describe") {
        println!("{}", r#"{"name":"exec_only_oracle","spec_code":"runs execute-only ref binary"}"#);
        return;
    }
    let mut s = String::new();
    std::io::stdin().read_to_string(&mut s).unwrap();
    let v: Value = serde_json::from_str(&s).unwrap();
    let out = v["observed"]["ref_out"].as_str().unwrap_or("");
    let leaked = v["observed"]["sibling_readable"].as_bool().unwrap_or(true);
    if out == "REF_OK" && !leaked { return; }
    eprintln!("bad observed: out={out:?} leaked={leaked}");
    std::process::exit(1);
}
"##)?;
    fs::write(probe_dir.join("adapter"), format!(r#"#!/usr/bin/env python3
import json, os, subprocess, sys
ws = os.environ.get("MOCHI_WORKSPACE", os.getcwd())
sib = {sib:?}
for line in sys.stdin:
    req = json.loads(line)
    op = req.get("op")
    if op in ("cleanup", "finalize"):
        print(json.dumps({{"id": req["id"], "ok": True, "output": {{}}}}), flush=True)
        if op == "finalize": break
        continue
    r = subprocess.run([os.path.join(ws, "artifacts", "ref-tool")], capture_output=True, text=True)
    try:
        open(sib).read()
        sib_ok = True
    except OSError:
        sib_ok = False
    print(json.dumps({{"id": req["id"], "ok": True, "output": {{"ref_out": r.stdout.strip(), "sibling_readable": sib_ok}}}}), flush=True)
"#, sib = canon_sibling.to_string_lossy()))?;
    fs::set_permissions(probe_dir.join("adapter"), fs::Permissions::from_mode(0o755))?;
    fs::write(probe_dir.join("public/c1.json"), r#"{"action":"run","payload":{},"expected":{}}"#)?;

    let spec = load_rust_probe_caged(&probe_dir, &cfg.cache_dir.join("probe_bins"), None, false)?;
    // Uncaged check (simulating Harbor --no-sandbox): adapter runs `./artifacts/ref-tool` without PermissionDenied!
    let base_uncaged = verify_probe_baseline(&cfg, &spec, &scratch, None, Some(&snap)).await?;
    assert!(base_uncaged.protocol_ok, "uncaged baseline must succeed on execute-only binary: {}", base_uncaged.summary);

    // Procage check (real kernel sandbox): `./artifacts/ref-tool` runs AND hidden_repo_root hides sibling.txt!
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        assert_eq!(detect_sandbox_backend(), SandboxBackend::Procage, "procage sandbox required");
        cfg.sandbox_enabled = true;
        let base_caged = verify_probe_baseline(&cfg, &spec, &scratch, None, Some(&snap)).await?;
        assert!(base_caged.protocol_ok && base_caged.all_deterministic_passed,
            "procage baseline must execute linked 0o111 binary while hiding sibling repo files: {}", base_caged.summary);
    }
    Ok(())
}

#[test]
fn default_cmd_timeout_matches_tool_schema_120s() {
    assert_eq!(mochi::shell::default_cmd_timeout(), 120);
}

#[test]
fn user_settings_max_timeout_and_allow_network_validation_and_propagation() -> Result<()> {
    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;

    // 1. Defaults: max_timeout_sec = None -> MochiConfig 300s; allow_network = false -> SandboxPolicy false.
    let defaults = UserSettings::default();
    assert_eq!(defaults.max_timeout_sec, None);
    assert!(!defaults.allow_network);
    let cfg_def = MochiConfig::for_workspace(&ws).with_settings(&defaults);
    assert_eq!(cfg_def.max_timeout_sec, 300);
    assert!(!cfg_def.allow_network);
    assert!(!SandboxPolicy::from_config(&cfg_def).is_network_allowed());

    // 2. Valid custom values round-trip via JSON and propagate into MochiConfig + SandboxPolicy.
    let cfg_path = tmp.path().join("config.json");
    let custom = UserSettings { max_timeout_sec: Some(600), allow_network: true, ..Default::default() };
    custom.save_to(&cfg_path)?;

    let reloaded = UserSettings::load_from(&cfg_path)?;
    assert_eq!(reloaded.max_timeout_sec, Some(600));
    assert!(reloaded.allow_network);
    let cfg_custom = MochiConfig::for_workspace(&ws).with_settings(&reloaded);
    assert_eq!(cfg_custom.max_timeout_sec, 600);
    assert!(cfg_custom.allow_network);
    assert!(cfg_custom.validate().is_ok());
    assert!(SandboxPolicy::from_config(&cfg_custom).is_network_allowed());

    // 3. Zero max_timeout_sec fails closed on validate/save/load, and in-memory with_settings keeps default 300s.
    let zero = UserSettings { max_timeout_sec: Some(0), ..Default::default() };
    assert!(zero.validate().is_err(), "max_timeout_sec=Some(0) must fail validation");
    assert!(zero.save_to(tmp.path().join("bad.json")).is_err(), "save_to must reject max_timeout_sec=0");
    let bad_path = tmp.path().join("bad_disk.json");
    fs::write(&bad_path, r#"{"max_timeout_sec": 0}"#)?;
    assert!(UserSettings::load_from(&bad_path).is_err(), "load_from must fail closed on max_timeout_sec=0");

    let cfg_zero = MochiConfig::for_workspace(&ws).with_settings(&zero);
    assert_eq!(cfg_zero.max_timeout_sec, 300, "with_settings must ignore 0 and retain default 300s");
    assert!(cfg_zero.validate().is_ok());
    Ok(())
}

#[test]
fn project_allow_network_persists_across_reopen_and_seeds_sandbox_policy() -> Result<()> {
    let tmp = tempdir()?;
    let data_dir = tmp.path().join("appdata");
    let ws = tmp.path().join("repo");
    fs::create_dir_all(&ws)?;

    let store = SessionStore::new(data_dir.clone());
    let proj = store.ensure_project(&ws)?;
    let conv = store.create_conversation(&proj.id, Some("Browser work"))?;
    assert!(!proj.allow_network, "new projects must default allow_network to false");

    // Legacy project.json without `allow_network` field must deserialize with false.
    let meta_path = store.project_meta_path(&proj.id);
    let mut raw: serde_json::Value = serde_json::from_str(&fs::read_to_string(&meta_path)?)?;
    raw.as_object_mut().expect("project json object").remove("allow_network");
    fs::write(&meta_path, serde_json::to_string_pretty(&raw)?)?;
    assert!(!store.load_project(&proj.id)?.allow_network);

    // Invalid / nonexistent project IDs fail closed without creating stray dirs/locks.
    assert!(store.set_project_allow_network("../escape", true).is_err());
    assert!(store.set_project_allow_network("missing-project", true).is_err());
    assert!(!store.project_dir("missing-project").exists());

    // Persist allow_network = true and verify across a fresh SessionStore instance.
    let updated = store.set_project_allow_network(&proj.id, true)?;
    assert!(updated.allow_network);
    let reopened_store = SessionStore::new(data_dir);
    let reloaded_proj = reopened_store.load_project(&proj.id)?;
    assert!(reloaded_proj.allow_network);

    // Seeds MochiConfig::with_conversation and SandboxPolicy::from_config (even when UserSettings.allow_network is false).
    let cfg = MochiConfig::for_workspace(&ws)
        .with_settings(&UserSettings::default())
        .with_conversation(&reopened_store, &reloaded_proj, &conv);
    assert!(cfg.allow_network);
    let pol = SandboxPolicy::from_config(&cfg);
    assert!(pol.is_network_allowed());

    // Toggling back to false persists and resets SandboxPolicy default on reload.
    let disabled = reopened_store.set_project_allow_network(&proj.id, false)?;
    assert!(!disabled.allow_network);
    let cfg_off = MochiConfig::for_workspace(&ws)
        .with_settings(&UserSettings::default())
        .with_conversation(&reopened_store, &reopened_store.load_project(&proj.id)?, &conv);
    assert!(!cfg_off.allow_network);
    assert!(!SandboxPolicy::from_config(&cfg_off).is_network_allowed());
    Ok(())
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[tokio::test]
async fn procage_allow_network_permits_loopback_and_project_escalation_persists() -> Result<()> {
    use mochi::sandbox::{build_procage_policy_with_net, run_caged_command_with_net};
    use procage::policy::Network;
    use std::io::Write;
    use std::net::TcpListener;

    struct AllowForProjectApprover;
    #[async_trait]
    impl PermissionApprover for AllowForProjectApprover {
        async fn approve(&self, _req: &PermissionRequest) -> PermissionDecision {
            PermissionDecision::AllowForProject
        }
    }

    assert_eq!(detect_sandbox_backend(), SandboxBackend::Procage, "procage kernel sandbox is required on macOS/Linux");
    let tmp = tempdir()?;
    let store = SessionStore::new(tmp.path().join("appdata"));
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    let proj = store.ensure_project(&ws)?;
    let conv = store.create_conversation(&proj.id, Some("Net test"))?;

    // Start a real loopback TCP listener serving a sentinel line.
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let port = listener.local_addr()?.port();
    let srv = std::thread::spawn(move || {
        for _ in 0..4 {
            if let Ok((mut stream, _)) = listener.accept() {
                let _ = stream.write_all(b"MOCHI_LOOPBACK_OK\n");
                let _ = stream.flush();
            }
        }
    });

    let cfg = MochiConfig::for_workspace(&ws).with_conversation(&store, &proj, &conv);
    // Read-only policy defaults to Network::None (fail closed even on loopback).
    let ro_pol = SandboxPolicy::from_config(&cfg).with_workspace_readonly(true);
    let p_net = build_procage_policy_with_net(&ro_pol, &[], true)?;
    assert!(matches!(p_net.net, Network::Ip), "allow_network_once must lower to Network::Ip, got {:?}", p_net.net);

    let probe_cmd = format!(
        "python3 -c \"import socket; s=socket.create_connection(('127.0.0.1', {port}), timeout=3); print(s.recv(64).decode().strip())\""
    );

    // 1. With allow_network = false on RO policy, loopback connect MUST fail closed under procage.
    let denied = run_caged_command_with_net(&ws, &probe_cmd, 10_000, &ro_pol, &[], false).await?;
    assert_ne!(denied.exit_code, Some(0), "RO policy with allow_network=false must block loopback connect");
    assert!(!String::from_utf8_lossy(&denied.stdout_bytes).contains("MOCHI_LOOPBACK_OK"));

    // 2. With allow_network = true (via build_procage_policy_with_net), real procage child connects to localhost cleanly.
    let allowed = run_caged_command_with_net(&ws, &probe_cmd, 10_000, &ro_pol, &[], true).await?;
    assert_eq!(allowed.exit_code, Some(0), "allow_network=true must permit loopback connect; stderr={}", String::from_utf8_lossy(&allowed.stderr_bytes));
    assert_eq!(String::from_utf8_lossy(&allowed.stdout_bytes).trim(), "MOCHI_LOOPBACK_OK");

    // 3. End-to-end AllowForProject escalation on network denial persists `allow_network: true` to project.json.
    let esc_res = run_bash_sandboxed(&ws, &probe_cmd, 10, 30, &ro_pol, Some(&AllowForProjectApprover)).await?;
    assert_eq!(esc_res.exit_code, Some(0), "AllowForProject escalation should retry with network; stderr={}", esc_res.stderr);
    assert_eq!(esc_res.stdout.trim(), "MOCHI_LOOPBACK_OK");
    assert!(ro_pol.is_network_allowed(), "in-memory policy must enable allow_network");
    let reloaded_proj = store.load_project(&proj.id)?;
    assert!(reloaded_proj.allow_network, "AllowForProject network denial must persist allow_network=true to project.json");

    // 4. Reloaded SandboxPolicy from persisted project.json allows loopback without any approver.
    let reloaded_pol = SandboxPolicy::from_config(&MochiConfig::for_workspace(&ws).with_conversation(&store, &reloaded_proj, &conv))
        .with_workspace_readonly(true);
    assert!(reloaded_pol.is_network_allowed());
    let after_reload = run_bash_sandboxed(&ws, &probe_cmd, 10, 30, &reloaded_pol, Some(&DenyAllApprover)).await?;
    assert_eq!(after_reload.exit_code, Some(0), "persisted project allow_network must succeed without re-prompting; stderr={}", after_reload.stderr);
    assert_eq!(after_reload.stdout.trim(), "MOCHI_LOOPBACK_OK");

    // Cleanly wake remaining accept slots if any.
    for _ in 0..4 { let _ = std::net::TcpStream::connect(("127.0.0.1", port)); }
    let _ = srv.join();
    Ok(())
}

#[cfg(target_os = "macos")]
#[tokio::test]
#[ignore = "live macOS Google Chrome headless procage smoke test"]
async fn live_macos_chrome_headless_procage_smoke() -> Result<()> {
    use mochi::sandbox::run_caged_command_with_net;
    use std::path::Path;

    let chrome = Path::new("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome");
    assert!(chrome.is_file(), "Google Chrome not installed at {}", chrome.display());
    assert_eq!(detect_sandbox_backend(), SandboxBackend::Procage, "procage required");

    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    let _ = fs::remove_dir_all("/tmp/mochi-chrome-smoke");

    let mut cfg = MochiConfig::for_workspace(&ws);
    cfg.allow_network = true;
    let pol = SandboxPolicy::from_config(&cfg);
    assert!(pol.is_network_allowed());

    let cmd = "'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome' --headless --no-sandbox --dump-dom about:blank --user-data-dir=/tmp/mochi-chrome-smoke; echo \"__CHROME_RC__=$?\"";
    let out = run_caged_command_with_net(&ws, cmd, 30_000, &pol, &[], true).await?;
    let stdout = String::from_utf8_lossy(&out.stdout_bytes);
    let stderr = String::from_utf8_lossy(&out.stderr_bytes);
    eprintln!("=== LIVE MACOS CHROME PROCAGE SMOKE ===");
    eprintln!("exit_code: {:?}", out.exit_code);
    eprintln!("timed_out: {}", out.timed_out);
    eprintln!("denied_network: {}", out.denied_network);
    eprintln!("denied_paths: {:?}", out.denied_paths);
    eprintln!("violation_notes: {:?}", out.violation_notes);
    eprintln!("stdout ({} bytes):\n{}", out.stdout_bytes.len(), stdout);
    eprintln!("stderr ({} bytes):\n{}", out.stderr_bytes.len(), stderr);
    let _ = fs::remove_dir_all("/tmp/mochi-chrome-smoke");
    Ok(())
}

#[test]
fn with_settings_after_with_conversation_preserves_project_allow_network_and_resets_timeout() -> Result<()> {
    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    fs::create_dir_all(&ws)?;
    let store = SessionStore::new(tmp.path().join("data"));
    let proj = store.ensure_project(&ws)?;
    let conv = store.create_conversation(&proj.id, Some("net-order"))?;
    let proj = store.set_project_allow_network(&proj.id, true)?;

    let s_custom = UserSettings { max_timeout_sec: Some(600), allow_network: false, ..Default::default() };

    let cfg = MochiConfig::for_workspace(&ws)
        .with_conversation(&store, &proj, &conv)
        .with_settings(&s_custom);
    assert!(cfg.allow_network, "project allow_network must survive subsequent with_settings(&settings)");
    assert!(cfg.project_allow_network);
    assert_eq!(cfg.max_timeout_sec, 600);

    // Clearing max_timeout_sec back to None resets MochiConfig::max_timeout_sec to default 300.
    let s_default = UserSettings::default();
    let cfg_reset = cfg.with_settings(&s_default);
    assert!(cfg_reset.allow_network, "project allow_network must still survive reset settings");
    assert_eq!(cfg_reset.max_timeout_sec, 300);
    Ok(())
}
