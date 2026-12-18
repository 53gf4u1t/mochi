//! Cross-module & adversarial tests for:
//! 1. Default isolation from shared external folders (`~/.agents/skills`, `.agents/skills`, `.claude/skills`, `.mcp.json`).
//! 2. Opt-in shared discovery sync (additions, removals, copy-on-edit `customized: true`, disable cleanup) with real git commits.
//! 3. Real OS kernel `procage` sandbox enforcement: Specifier/Executor/SystemEnhancer get R/W + `git` in Mochi extensions,
//!    while shared external folders stay kernel-denied for writes and Exploiter/FactAgent stay RO on persistent extensions.
//! 4. Role-sliced multi-agent skills (`SKILL.md` + `roles/{companion,specifier,exploiter,executor,fact_agent}.md`).
//! 5. Single universal SQLite FTS5 discovery (40 extensions, static KV-cache-safe prompt, concurrent search zero SQLITE_BUSY).
//! 6. Fail-closed Host MCP approval gate (`confirm_new_mcps == true` + fingerprint invalidation on mutation).
//! 7. `SystemEnhancer` post-task evolution: verified pass promotes ephemeral skill + commits; failed unverified run never promotes;
//!    regression triggers `git revert`.
//! 8. `ModelRole::SystemEnhancer` persistence & legacy fallback.

use anyhow::Result;
use mochi::{
    config::{ExtensionsSettings, MochiConfig, ModelProfile, ModelRole, UserSettings},
    ext_maintainer::{
        PostTaskEvolutionTrigger, run_post_task_evolution, should_run_post_task_evolution,
    },
    ext_router::{AgentRole, ExtensionsStore},
    ext_store::{
        ensure_extensions_repo, extensions_mcp_path, extensions_root, extensions_skills_dir,
        git_commit_if_dirty, git_history, search_extensions_fts, sync_from_settings,
    },
    llm::{MockLlmClient, ResponseItem},
    mcp_client::McpManager,
    mcp_config::{McpConfigFile, McpServerSpec, save_mcp_file},
    sandbox::{AllowAllApprover, DenyAllApprover, SandboxBackend, SandboxPolicy, detect_sandbox_backend, run_caged_command},
    session::SessionStore,
    skills::{discover_skills, discover_skills_in, exec_read_skill_for_role, format_skills_index_cli},
};
use serde_json::json;
use std::{collections::BTreeMap, fs, path::Path, sync::Arc};
use tempfile::tempdir;

fn write_skill(root: &Path, name: &str, desc: &str, body: &str) -> Result<()> {
    let dir = root.join(name);
    fs::create_dir_all(&dir)?;
    fs::write(
        dir.join("SKILL.md"),
        format!("---\nname: {name}\ndescription: {desc}\n---\n{body}\n"),
    )?;
    Ok(())
}

#[test]
fn default_isolation_opt_in_sync_copy_on_edit_and_git_history() -> Result<()> {
    let tmp = tempdir()?;
    let ws = tmp.path().join("workspace");
    let cfg_dir = tmp.path().join("cfg");
    let data_dir = tmp.path().join("data");
    fs::create_dir_all(ws.join(".agents/skills"))?;
    fs::create_dir_all(ws.join(".claude/skills"))?;
    fs::create_dir_all(&cfg_dir)?;
    fs::create_dir_all(&data_dir)?;

    write_skill(&ws.join(".agents/skills"), "shared-alpha", "Alpha workflow", "Upstream alpha v1")?;
    write_skill(&ws.join(".claude/skills"), "shared-beta", "Beta workflow", "Upstream beta v1")?;

    // 1. Default settings (all sync_* == false): Mochi discovers ZERO skills from shared dirs!
    let store = ExtensionsStore::default();
    let default_settings = UserSettings::default();
    assert!(!default_settings.extensions.sync_user_agents_skills);
    assert!(!default_settings.extensions.sync_project_shared_skills);
    assert!(!default_settings.extensions.sync_project_mcp);
    assert!(!default_settings.extensions.sync_external_plugins);
    assert!(default_settings.extensions.auto_evolve);
    assert!(default_settings.extensions.confirm_new_mcps);

    let initial = discover_skills(&ws, &data_dir, &store);
    assert!(initial.is_empty(), "default isolated Mochi must ignore .agents/.claude skills, got: {initial:?}");

    // 2. Opt-in `sync_project_shared_skills`: syncs both into `<data_dir>/extensions/` with git commit; shared dirs untouched!
    let mut settings = default_settings.clone();
    settings.extensions.sync_project_shared_skills = true;
    let rep1 = sync_from_settings(&ws, &data_dir, &settings)?;
    assert_eq!(rep1.imported.len(), 2, "expected 2 imported skills, got {rep1:?}");
    let synced = discover_skills(&ws, &data_dir, &store);
    assert_eq!(synced.len(), 2);
    assert!(synced.iter().all(|s| s.source == "synced"));

    // 3. Copy-on-edit: Mochi customizes `shared-alpha` inside `<data_dir>/extensions/skills/shared-alpha`.
    let ext_root = extensions_root(&data_dir);
    let alpha_mochi = extensions_skills_dir(&data_dir).join("shared-alpha/SKILL.md");
    fs::write(
        &alpha_mochi,
        "---\nname: shared-alpha\ndescription: Alpha Mochi-adapted\n---\nMochi multi-agent version\n",
    )?;
    assert!(git_commit_if_dirty(&ext_root, "adapt(skill/shared-alpha): tailor for Mochi roles")?);

    // 4. Upstream mutates `shared-alpha` AND deletes `shared-beta` in shared folders.
    write_skill(&ws.join(".agents/skills"), "shared-alpha", "Alpha upstream v2", "Upstream overwrite attempt")?;
    fs::remove_dir_all(ws.join(".claude/skills/shared-beta"))?;

    let rep2 = sync_from_settings(&ws, &data_dir, &settings)?;
    assert_eq!(rep2.removed.len(), 1, "unmodified upstream-deleted shared-beta must be removed: {rep2:?}");
    let after_upstream = discover_skills(&ws, &data_dir, &store);
    assert_eq!(after_upstream.len(), 1);
    assert_eq!(after_upstream[0].name, "shared-alpha");
    assert_eq!(after_upstream[0].source, "adapted", "customized copy must be marked adapted");
    assert!(
        fs::read_to_string(&alpha_mochi)?.contains("Mochi multi-agent version"),
        "upstream edit must NEVER clobber Mochi's customized skill"
    );
    // Shared external folder still holds upstream v2 completely untouched by Mochi!
    assert!(
        fs::read_to_string(ws.join(".agents/skills/shared-alpha/SKILL.md"))?
            .contains("Upstream overwrite attempt")
    );

    // 5. Upstream deletes `shared-alpha` too -> Mochi detaches & preserves its customized version!
    fs::remove_dir_all(ws.join(".agents/skills/shared-alpha"))?;
    let rep3 = sync_from_settings(&ws, &data_dir, &settings)?;
    assert_eq!(rep3.detached.len(), 1, "customized skill must detach on upstream deletion: {rep3:?}");
    assert!(alpha_mochi.exists(), "customized skill must survive upstream deletion");

    // 6. Verify clean Conventional Commit git history exists for full audit & revertability.
    let hist = git_history(&data_dir, 20);
    assert!(hist.len() >= 3, "expected >=3 git commits in extensions repo, got: {hist:?}");
    assert!(hist.iter().any(|c| c.subject.contains("adapt(skill/shared-alpha)")));
    assert!(hist.iter().any(|c| c.subject.contains("chore(sync)")));
    Ok(())
}

#[test]
fn role_sliced_skills_and_single_universal_fts5_scale_and_concurrency() -> Result<()> {
    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    let data_dir = tmp.path().join("data");
    let eph_dir = tmp.path().join("eph");
    fs::create_dir_all(&ws)?;
    let _ = ensure_extensions_repo(&data_dir)?;
    let skills_root = extensions_skills_dir(&data_dir);

    // Role-sliced Mochi-native skill
    let sdir = skills_root.join("dcf-valuation");
    fs::create_dir_all(sdir.join("roles"))?;
    fs::create_dir_all(sdir.join("scripts"))?;
    fs::write(
        sdir.join("SKILL.md"),
        "---\nname: dcf-valuation\ndescription: Discounted cash flow financial modeling\n---\nCore DCF overview.\n",
    )?;
    fs::write(sdir.join("roles/companion.md"), "Ask user about WACC and terminal growth assumptions.")?;
    fs::write(sdir.join("roles/exploiter.md"), "Attack sign errors in net working capital and discounting.")?;
    fs::write(sdir.join("roles/executor.md"), "Use numpy/pandas vectorized cash flow schedules.")?;
    fs::write(sdir.join("scripts/check_wacc.py"), "print('ok')\n")?;

    // Populate 40 total skills to verify flat static prompt & fast FTS5 scaling!
    for i in 0..39 {
        write_skill(
            &skills_root,
            &format!("domain-skill-{i:02}"),
            &format!("Specialized workflow #{i} for telemetry cluster {i}"),
            &format!("Detailed body for domain-skill-{i:02}"),
        )?;
    }

    let store = ExtensionsStore::default();
    let discovered = discover_skills_in(&ws, &data_dir, Some(&eph_dir), &store);
    assert_eq!(discovered.len(), 40);

    // Role-slicing isolation: Companion NEVER sees Executor/Exploiter slices; Exploiter sees roles/exploiter.md!
    let comp_text = exec_read_skill_for_role(&discovered, Some(AgentRole::Companion), "dcf-valuation", None);
    assert!(comp_text.contains("Core DCF overview."));
    assert!(comp_text.contains("Ask user about WACC"));
    assert!(!comp_text.contains("numpy/pandas"), "Companion must NOT receive Executor slice");
    assert!(!comp_text.contains("Attack sign errors"), "Companion must NOT receive Exploiter slice");

    let exp_text = exec_read_skill_for_role(&discovered, Some(AgentRole::Exploiter), "dcf-valuation", None);
    assert!(exp_text.contains("Attack sign errors"));
    assert!(exp_text.contains("scripts/check_wacc.py"));
    assert!(!exp_text.contains("Ask user about WACC"));

    // Single universal FTS5 CLI prompt hint is 100% static (KV-cache safe regardless of extension count).
    assert!(format_skills_index_cli().contains("mochi ext search"));

    // FTS5 BM25 returns exact top match & supports concurrent threads with zero SQLITE_BUSY!
    let hits = search_extensions_fts(&ws, &data_dir, Some(&eph_dir), &store, Some(AgentRole::Executor), "discounted cash flow", 5)?;
    assert!(!hits.is_empty());
    assert_eq!(hits[0].name, "dcf-valuation");

    let handles: Vec<_> = (0..6)
        .map(|i| {
            let (ws_c, dd_c, ep_c, st_c) = (ws.clone(), data_dir.clone(), eph_dir.clone(), store.clone());
            std::thread::spawn(move || {
                search_extensions_fts(
                    &ws_c,
                    &dd_c,
                    Some(&ep_c),
                    &st_c,
                    Some(AgentRole::Executor),
                    &format!("telemetry cluster {i}"),
                    5,
                )
            })
        })
        .collect();
    for h in handles {
        let res = h.join().expect("thread join")?;
        assert!(!res.is_empty(), "concurrent FTS5 query must return hits without SQLITE_BUSY");
    }
    Ok(())
}

#[tokio::test]
async fn procage_sandbox_allows_mochi_extensions_rw_and_blocks_shared_external_writes() -> Result<()> {
    assert_eq!(
        detect_sandbox_backend(),
        SandboxBackend::Procage,
        "procage kernel sandbox is required on macOS/Linux for extension isolation tests"
    );
    let tmp = tempdir()?;
    let ws = tmp.path().join("workspace");
    let data_dir = tmp.path().join("data");
    let shared_dir = ws.join(".agents/skills");
    fs::create_dir_all(&shared_dir)?;
    write_skill(&shared_dir, "keep-me", "Shared skill", "DO NOT MUTATE")?;

    let store = SessionStore::new(data_dir.clone());
    let proj = store.ensure_project(&ws)?;
    let conv = store.create_conversation(&proj.id, Some("Sandbox Ext Test"))?;
    let mut cfg = MochiConfig::for_workspace(&ws).with_conversation(&store, &proj, &conv);
    cfg.extensions_settings = ExtensionsSettings {
        sync_project_shared_skills: true,
        ..ExtensionsSettings::default()
    };

    // 1. Specifier/Executor policy (`writable = true`): CAN write + `git commit` inside `$MOCHI_EXTENSIONS_DIR`
    //    and `$MOCHI_EPHEMERAL_EXTENSIONS_DIR`, while writes to `<ws>/.agents/skills` are KERNEL-DENIED!
    let exec_pol = SandboxPolicy::from_config(&cfg).with_extensions_from_config(&cfg, true);
    let ok_out = run_caged_command(
        &ws,
        "mkdir -p \"$MOCHI_EXTENSIONS_DIR/skills/agent-created\" \"$MOCHI_EPHEMERAL_EXTENSIONS_DIR/skills/eph-1\" && \
         printf -- '---\\nname: agent-created\\ndescription: created in sandbox\\n---\\nhello\\n' > \"$MOCHI_EXTENSIONS_DIR/skills/agent-created/SKILL.md\" && \
         git -C \"$MOCHI_EXTENSIONS_DIR\" add -A && \
         git -C \"$MOCHI_EXTENSIONS_DIR\" commit -m 'feat(skill/agent-created): created inside procage' && \
         echo ok > \"$MOCHI_EPHEMERAL_EXTENSIONS_DIR/skills/eph-1/SKILL.md\"",
        10_000,
        &exec_pol,
        &[],
    )
    .await?;
    assert_eq!(
        ok_out.exit_code,
        Some(0),
        "Executor must have full bash + git R/W in Mochi extensions dir; stderr={}",
        String::from_utf8_lossy(&ok_out.stderr_bytes)
    );
    assert!(extensions_skills_dir(&data_dir).join("agent-created/SKILL.md").is_file());

    // Attempt to mutate shared external dir `<ws>/.agents/skills` even from R/W Executor -> KERNEL-DENIED!
    let denied_shared = run_caged_command(
        &ws,
        "echo PWNED >> .agents/skills/keep-me/SKILL.md",
        5_000,
        &exec_pol,
        &[],
    )
    .await?;
    assert_ne!(denied_shared.exit_code, Some(0), "shared external skill folder must be kernel read-only even for Executor");
    assert!(!fs::read_to_string(shared_dir.join("keep-me/SKILL.md"))?.contains("PWNED"));

    // 2. Exploiter / ProjectFactAgent policy (`writable = false`): CAN read `$MOCHI_EXTENSIONS_DIR`,
    //    CANNOT write to `$MOCHI_EXTENSIONS_DIR`!
    let ro_pol = SandboxPolicy::from_config(&cfg)
        .with_workspace_readonly(true)
        .with_scratchpad_only_writes(true)
        .with_extensions_from_config(&cfg, false);
    let read_ok = run_caged_command(&ws, "cat \"$MOCHI_EXTENSIONS_DIR/skills/agent-created/SKILL.md\"", 5_000, &ro_pol, &[]).await?;
    assert_eq!(read_ok.exit_code, Some(0));
    let write_denied = run_caged_command(&ws, "echo BAD >> \"$MOCHI_EXTENSIONS_DIR/skills/agent-created/SKILL.md\"", 5_000, &ro_pol, &[]).await?;
    assert_ne!(write_denied.exit_code, Some(0), "read-only agent must be kernel-blocked from mutating persistent extensions");
    Ok(())
}

#[tokio::test]
async fn host_mcp_approval_gate_fails_closed_and_invalidates_on_mutation() -> Result<()> {
    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    let cfg_dir = tmp.path().join("cfg");
    let data_dir = tmp.path().join("data");
    fs::create_dir_all(&ws)?;
    fs::create_dir_all(&cfg_dir)?;
    let _ = ensure_extensions_repo(&data_dir)?;

    let mut mcp_cfg = McpConfigFile::default();
    let spec_v1 = McpServerSpec {
        command: Some("/bin/false".into()),
        args: vec!["--v1".into()],
        env: BTreeMap::new(),
        url: None,
        headers: BTreeMap::new(),
    };
    mcp_cfg.mcp_servers.insert("agent_added".into(), spec_v1.clone());
    save_mcp_file(&extensions_mcp_path(&data_dir), &mcp_cfg)?;

    let store = ExtensionsStore::default();
    // 1. No approver + confirm_new_mcps=true -> FAILS CLOSED before spawning!
    let mgr_no_approver = McpManager::new(ws.clone(), cfg_dir.clone(), data_dir.clone(), store.clone(), &[])
        .with_confirm_new_mcps(true, None);
    let err1 = mgr_no_approver.probe_server("agent_added").await.unwrap_err().to_string();
    assert!(err1.contains("requires approval"), "expected fail-closed approval error, got: {err1}");

    // 2. DenyAllApprover -> FAILS CLOSED with user denial!
    let mgr_deny = McpManager::new(ws.clone(), cfg_dir.clone(), data_dir.clone(), store.clone(), &[])
        .with_confirm_new_mcps(true, Some(Arc::new(DenyAllApprover)));
    let err2 = mgr_deny.probe_server("agent_added").await.unwrap_err().to_string();
    assert!(err2.contains("denied"), "expected denial error, got: {err2}");

    // 3. Approve v1 hash -> approval passes (reaches handshake/spawn stage), then mutating args re-triggers gate!
    let mut approved_store = store.clone();
    approved_store.approve_mcp_hash("agent_added", spec_v1.fingerprint());
    approved_store.save_to(&ExtensionsStore::path_in(&cfg_dir))?;

    let mgr_allow = McpManager::new(ws.clone(), cfg_dir.clone(), data_dir.clone(), approved_store.clone(), &[])
        .with_confirm_new_mcps(true, Some(Arc::new(AllowAllApprover)));
    let err3 = mgr_allow.probe_server("agent_added").await.unwrap_err().to_string();
    assert!(!err3.contains("requires approval") && !err3.contains("denied"), "approved v1 must pass approval gate, got: {err3}");

    // Now mutate command args -> fingerprint changes -> fails closed again!
    let spec_v2 = McpServerSpec {
        command: Some("/bin/false".into()),
        args: vec!["--v2-mutated".into()],
        env: BTreeMap::new(),
        url: None,
        headers: BTreeMap::new(),
    };
    assert_ne!(spec_v1.fingerprint(), spec_v2.fingerprint());
    mcp_cfg.mcp_servers.insert("agent_added".into(), spec_v2);
    save_mcp_file(&extensions_mcp_path(&data_dir), &mcp_cfg)?;
    let mgr_mutated = McpManager::new(ws, cfg_dir, data_dir, approved_store, &[])
        .with_confirm_new_mcps(true, None);
    let err4 = mgr_mutated.probe_server("agent_added").await.unwrap_err().to_string();
    assert!(err4.contains("requires approval"), "mutated MCP must re-trigger fail-closed approval gate, got: {err4}");
    Ok(())
}

#[tokio::test]
async fn system_enhancer_promotes_verified_skill_skips_unverified_and_reverts_regression() -> Result<()> {
    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    let data_dir = tmp.path().join("data");
    fs::create_dir_all(&ws)?;

    let store = SessionStore::new(data_dir.clone());
    let proj = store.ensure_project(&ws)?;
    let conv = store.create_conversation(&proj.id, Some("Evolution Test"))?;
    let mut cfg = MochiConfig::for_workspace(&ws).with_conversation(&store, &proj, &conv);
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    assert_eq!(detect_sandbox_backend(), SandboxBackend::Procage, "procage kernel sandbox is required on macOS/Linux");
    cfg.sandbox_enabled = cfg!(any(target_os = "macos", target_os = "linux"));
    let ext_dir = ensure_extensions_repo(&data_dir)?;
    let eph_dir = cfg.ephemeral_extensions_dir();
    write_skill(&eph_dir.join("skills"), "csv-reconcile", "Reconcile financial CSVs", "Verified pattern")?;

    // 1. Unverified failed run with no used extensions -> NEVER triggers evolution!
    let failed_unused = PostTaskEvolutionTrigger {
        probes_passed: false,
        summary: "failed".into(),
        exploiter_rounds: 0,
        appeal_count: 1,
        web_research_used: true,
        user_feedback_turns: 3,
        used_extensions: Vec::new(),
        ephemeral_dir: eph_dir.clone(),
        conversation_dir: cfg.conversation_dir.clone(),
    };
    assert!(
        !should_run_post_task_evolution(&cfg, &failed_unused),
        "failed unverified run with no used extensions must never promote skills"
    );

    // 2. Verified pass (`probes_passed = true`) -> SystemEnhancer promotes ephemeral skill & commits cleanly!
    let mock_promote = Arc::new(MockLlmClient::new(vec![
        vec![
            ResponseItem::function_call("p1", "plan", mochi::protocol::sample_plan_json(false, &[])),
            ResponseItem::FunctionCall {
                call_id: "c1".into(),
                name: "bash".into(),
                arguments: json!({
                    "command": "cp -R \"$MOCHI_EPHEMERAL_EXTENSIONS_DIR/skills/csv-reconcile\" \"$MOCHI_EXTENSIONS_DIR/skills/csv-reconcile\" && git -C \"$MOCHI_EXTENSIONS_DIR\" add -A && git -C \"$MOCHI_EXTENSIONS_DIR\" commit -m 'feat(skill/csv-reconcile): promote verified CSV workflow'",
                    "timeout_sec": 30,
                    "reason": "promote verified csv-reconcile ephemeral skill into persistent git repo"
                })
                .to_string(),
            },
        ],
        vec![
            ResponseItem::function_call("p2", "plan", mochi::protocol::sample_plan_json(true, &[])),
            ResponseItem::FunctionCall {
                call_id: "c2".into(),
                name: "done".into(),
                arguments: json!({"summary": "Promoted verified csv-reconcile skill.", "reason": "verified promotion committed cleanly to extensions git repo"}).to_string(),
            },
        ],
    ]));
    let pass_trigger = PostTaskEvolutionTrigger {
        probes_passed: true,
        summary: "All probes passed".into(),
        exploiter_rounds: 1,
        appeal_count: 0,
        web_research_used: false,
        user_feedback_turns: 0,
        used_extensions: Vec::new(),
        ephemeral_dir: eph_dir.clone(),
        conversation_dir: cfg.conversation_dir.clone(),
    };
    let milestone1 = run_post_task_evolution(&cfg, mock_promote, pass_trigger).await?;
    assert!(
        milestone1.as_deref().is_some_and(|m| m.contains("feat(skill/csv-reconcile)")),
        "expected promotion milestone, got: {milestone1:?}"
    );
    assert!(ext_dir.join("skills/csv-reconcile/SKILL.md").is_file());

    // 3. Regression on a subsequent run using `csv-reconcile` -> SystemEnhancer runs `git revert --no-edit HEAD`!
    let mock_revert = Arc::new(MockLlmClient::new(vec![
        vec![
            ResponseItem::function_call("rp1", "plan", mochi::protocol::sample_plan_json(false, &[])),
            ResponseItem::FunctionCall {
                call_id: "r1".into(),
                name: "bash".into(),
                arguments: json!({
                    "command": "git -C \"$MOCHI_EXTENSIONS_DIR\" revert --no-edit HEAD",
                    "timeout_sec": 30,
                    "reason": "revert regressive csv-reconcile commit after probe failure"
                })
                .to_string(),
            },
        ],
        vec![
            ResponseItem::function_call("rp2", "plan", mochi::protocol::sample_plan_json(true, &[])),
            ResponseItem::FunctionCall {
                call_id: "r2".into(),
                name: "done".into(),
                arguments: json!({"summary": "Reverted regressive csv-reconcile commit.", "reason": "git revert succeeded and cleaned regression"}).to_string(),
            },
        ],
    ]));
    let reg_trigger = PostTaskEvolutionTrigger {
        probes_passed: false,
        summary: "Probe failed after following csv-reconcile".into(),
        exploiter_rounds: 0,
        appeal_count: 0,
        web_research_used: false,
        user_feedback_turns: 0,
        used_extensions: vec!["csv-reconcile".into()],
        ephemeral_dir: eph_dir,
        conversation_dir: cfg.conversation_dir.clone(),
    };
    assert!(should_run_post_task_evolution(&cfg, &reg_trigger));
    let milestone2 = run_post_task_evolution(&cfg, mock_revert, reg_trigger).await?;
    assert!(
        milestone2.as_deref().is_some_and(|m| m.to_ascii_lowercase().contains("revert")),
        "expected revert milestone, got: {milestone2:?}"
    );
    assert!(
        !ext_dir.join("skills/csv-reconcile/SKILL.md").exists(),
        "git revert must remove the regressive skill cleanly"
    );
    Ok(())
}

#[test]
fn system_enhancer_model_role_persistence_and_legacy_fallback() -> Result<()> {
    let tmp = tempdir()?;
    let cfg_path = tmp.path().join("config.json");

    // 1. Legacy JSON without `enhancer_model` or `extensions` loads cleanly and falls back to `specifier_model`.
    fs::write(
        &cfg_path,
        r#"{"provider":"openrouter","specifier_model":"openrouter:deepseek/deepseek-v3.2"}"#,
    )?;
    let loaded = UserSettings::load_from(&cfg_path)?;
    assert_eq!(loaded.model_for_role(ModelRole::SystemEnhancer), "openrouter:deepseek/deepseek-v3.2");
    assert!(!loaded.extensions.sync_user_agents_skills);
    assert!(loaded.extensions.auto_evolve);
    assert!(loaded.extensions.confirm_new_mcps);

    // 2. FreeLLMApi default profile sets `enhancer_model = "freellmapi:auto"`.
    let fl_prof = ModelProfile::freellmapi_default();
    assert_eq!(fl_prof.enhancer_model, "freellmapi:auto");

    // 3. Explicit override persists cleanly across save/reload.
    let mut s = loaded;
    s.set_model_for_role(ModelRole::SystemEnhancer, "openrouter:anthropic/claude-sonnet-4".into());
    s.extensions.auto_evolve = false;
    s.save_to(&cfg_path)?;
    let reloaded = UserSettings::load_from(&cfg_path)?;
    assert_eq!(reloaded.model_for_role(ModelRole::SystemEnhancer), "openrouter:anthropic/claude-sonnet-4");
    assert!(!reloaded.extensions.auto_evolve);
    Ok(())
}

#[test]
fn concurrent_extensions_repo_init_never_hits_git_index_lock_race() -> Result<()> {
    let tmp = tempdir()?;
    let data_dir = tmp.path().join("data");
    let handles: Vec<_> = (0..8)
        .map(|_| {
            let dd = data_dir.clone();
            std::thread::spawn(move || ensure_extensions_repo(&dd))
        })
        .collect();
    for h in handles {
        let p = h.join().expect("thread join")?;
        assert!(p.join(".git").exists());
    }
    let hist = git_history(&data_dir, 10);
    assert_eq!(hist.len(), 1, "concurrent init must produce exactly 1 clean initial commit, got: {hist:?}");
    Ok(())
}

#[test]
fn role_weighted_protocols_and_evolution_conversation_signals() -> Result<()> {
    use mochi::prompts::{
        companion_system_prompt, executor_decision_protocol, exploiter_system_prompt,
        specifier_system_prompt, verification_tooling_protocol,
    };
    use mochi::transcript::Transcript;

    // 1. Role-weighted protocols attack root biases from first principles without rigid example menus.
    let exec_proto = executor_decision_protocol(true);
    assert!(exec_proto.contains("Lazily-smart default"));
    assert!(exec_proto.contains("already solved it well"));
    assert!(exec_proto.contains("estimate unaided limits"));
    assert!(exec_proto.contains("Causal reflection"));
    assert!(
        !exec_proto.contains("UI/prompt/asset libraries"),
        "executor protocol must avoid stuffed parenthetical example menus"
    );

    let spec_v = verification_tooling_protocol(true, false);
    assert!(spec_v.contains("Probe pass == Task pass"));
    assert!(spec_v.contains("Replicate shared/sensitive targets locally"));

    let expl_v = verification_tooling_protocol(false, true);
    assert!(expl_v.contains("Probe pass == Task pass"));
    assert!(expl_v.contains("DETRIMENTAL mismatches"));

    let comp = companion_system_prompt("", "/ws", "/cs", "/ps", "/ca", "/e", "/ep", true, false, Some("/full.jsonl"));
    assert!(comp.contains("Challenge weak or contradictory framing"));
    assert!(comp.contains("~60% ASD-STE100"));
    assert!(comp.contains("offline"));
    assert!(comp.contains("ask_project_fact"));

    let spec = specifier_system_prompt("", "/ws", "api", "/p/api", "/ps", "/cs", "/ca", "/e", "/ep", true, None);
    assert!(spec.contains("Probe Folder Layout") && spec.contains("public/<case_id>.json") && spec.contains("private/<case_id>.json"));
    assert!(spec.contains("Replicate shared/sensitive targets locally"));
    assert!(spec.len() < 3_800, "Specifier system prompt must stay ultra-lean (<3.8 KB), got {} bytes", spec.len());

    let expl = exploiter_system_prompt("/ws", "api", "/p/api", "/cs", "/ps", "/e", "/ep", None);
    assert!(expl.contains("report_false_output_accepted") && expl.contains("report_broken_impl_accepted") && expl.contains("report_valid_output_rejected"));

    // 2. PostTaskEvolutionTrigger::from_conversation parses real TranscriptRecord logs accurately
    //    (no false positives from system prompts or prefix-matching skill names).
    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    let data_dir = tmp.path().join("data");
    fs::create_dir_all(&ws)?;
    let store = SessionStore::new(data_dir.clone());
    let proj = store.ensure_project(&ws)?;
    let conv = store.create_conversation(&proj.id, Some("Signals"))?;
    let cfg = MochiConfig::for_workspace(&ws).with_conversation(&store, &proj, &conv);
    let ext_dir = ensure_extensions_repo(&data_dir)?;
    write_skill(&ext_dir.join("skills"), "shader", "Short prefix skill", "Prefix only")?;
    write_skill(&ext_dir.join("skills"), "shader-craft", "Shader craft", "Real tools")?;
    write_skill(&ext_dir.join("skills"), "pdf-audit", "PDF audit", "Real tools")?;

    // Trivial single-turn pass with exploiter system prompt mentioning tool names (0 actual calls) -> skipped.
    let mut comp_t = Transcript::new("sys", Some(cfg.companion_transcript_path()))?;
    comp_t.push_envelope(mochi::envelope::Entity::User, mochi::envelope::EnvelopeEvent::UserMessage, "build it", mochi::envelope::EnvelopeMeta::default(), 1)?;
    let subconvs = cfg.conversation_dir.join("subconversations");
    fs::create_dir_all(&subconvs)?;
    let mut expl_t = Transcript::new(
        "System mentions \"report_false_output_accepted\" and \"report_broken_impl_accepted\" in instructions.",
        Some(subconvs.join("exploiter_api.jsonl")),
    )?;
    let trivial = PostTaskEvolutionTrigger::from_conversation(&cfg, true, "ok".into(), 0);
    assert!(!trivial.web_research_used);
    assert_eq!(trivial.user_feedback_turns, 0);
    assert_eq!(trivial.exploiter_rounds, 0, "developer prompt text must not count as exploiter bypasses");
    assert!(trivial.used_extensions.is_empty());
    assert!(!should_run_post_task_evolution(&cfg, &trivial));

    // Web research used on a verified pass -> triggers evolution!
    fs::create_dir_all(cfg.research_dir())?;
    fs::write(cfg.research_dir().join("wr-1.jsonl"), "{}\n")?;
    let web_pass = PostTaskEvolutionTrigger::from_conversation(&cfg, true, "ok".into(), 0);
    assert!(web_pass.web_research_used);
    assert!(should_run_post_task_evolution(&cfg, &web_pass));

    // Real structured Transcript calls: user feedback + exploiter FunctionCall + bash/read_skill refs.
    // Must detect `shader-craft` and `pdf-audit` WITHOUT false-positiving on prefix skill `shader`!
    fs::remove_dir_all(cfg.research_dir())?;
    comp_t.push_envelope(mochi::envelope::Entity::User, mochi::envelope::EnvelopeEvent::UserMessage, "too plain, iterate visually", mochi::envelope::EnvelopeMeta::default(), 2)?;
    expl_t.push(ResponseItem::FunctionCall {
        call_id: "e1".into(),
        name: "report_false_output_accepted".into(),
        arguments: json!({"why_wrong": "empty output", "case_id": "r1", "false_output_json": "{}"}).to_string(),
    })?;
    let mut exec_t = Transcript::new("sys", Some(subconvs.join("exec_api.jsonl")))?;
    exec_t.push(ResponseItem::FunctionCall {
        call_id: "b1".into(),
        name: "bash".into(),
        arguments: json!({"command": "cat $MOCHI_EXTENSIONS_DIR/skills/shader-craft/SKILL.md"}).to_string(),
    })?;
    exec_t.push(ResponseItem::FunctionCall {
        call_id: "r1".into(),
        name: "read_skill".into(),
        arguments: json!({"name": "pdf-audit"}).to_string(),
    })?;
    let rich = PostTaskEvolutionTrigger::from_conversation(&cfg, true, "ok".into(), 0);
    assert!(!rich.web_research_used);
    assert_eq!(rich.user_feedback_turns, 1);
    assert_eq!(rich.exploiter_rounds, 1);
    assert_eq!(
        rich.used_extensions,
        vec!["pdf-audit".to_string(), "shader-craft".to_string()],
        "must match exact skills via structured calls without prefix false-positive on `shader`"
    );
    assert!(should_run_post_task_evolution(&cfg, &rich));

    // 3. When 0 extensions are installed, task_hints, search_extensions(queries), and read_skill
    //    say so explicitly (preventing multi-turn guessing loops and parallel fan-out).
    let empty_tmp = tempdir()?;
    let empty_ws = empty_tmp.path().join("ws");
    let empty_data = empty_tmp.path().join("data");
    fs::create_dir_all(&empty_ws)?;
    let empty_store = SessionStore::new(empty_data.clone());
    let empty_proj = empty_store.ensure_project(&empty_ws)?;
    let empty_conv = empty_store.create_conversation(&empty_proj.id, Some("Empty"))?;
    let empty_cfg = MochiConfig::for_workspace(&empty_ws).with_conversation(&empty_store, &empty_proj, &empty_conv);
    let rt_handle = tokio::runtime::Runtime::new()?;
    let ext_rt = mochi::ext_runtime::AgentExtensions::load_for_config(&empty_cfg, AgentRole::Specifier);
    assert_eq!(ext_rt.task_hints("gsea pathway"), "\n[Extensions: 0 installed]");
    let search_out = rt_handle
        .block_on(ext_rt.try_handle_call("search_extensions", r#"{"queries":["gsea","bioinformatics"]}"#))
        .unwrap_or_default();
    assert_eq!(search_out, "0 extensions installed.");
    let read_out = rt_handle
        .block_on(ext_rt.try_handle_call("read_skill", r#"{"name":"data-analysis","file":""}"#))
        .unwrap_or_default();
    assert_eq!(read_out, "0 skills installed.");
    // Universal CLI extension prompt stays static with zero duplicated footers.
    let aug_once = rt_handle.block_on(ext_rt.augment_for_bash("sys".into()));
    assert!(aug_once.contains("mochi ext search"));

    // 4. Batch `search_extensions(queries: [...])` executes multiple queries in 1 call and deduplicates hits.
    let batch_tmp = tempdir()?;
    let batch_ws = batch_tmp.path().join("ws");
    let batch_data = batch_tmp.path().join("data");
    let batch_cfg_dir = batch_tmp.path().join("cfg");
    fs::create_dir_all(&batch_ws)?;
    fs::create_dir_all(&batch_cfg_dir)?;
    let skills_root = batch_data.join("extensions/skills");
    write_skill(&skills_root, "alpha-rust", "Rust cargo profiling and flamegraphs", "Use cargo-flamegraph.")?;
    write_skill(&skills_root, "beta-sql", "PostgreSQL index tuning and EXPLAIN plans", "Check pg_stat_statements.")?;
    let batch_ext = mochi::ext_runtime::AgentExtensions::load(&batch_ws, &batch_cfg_dir, &batch_data, &[], AgentRole::Specifier);
    let batch_out = rt_handle
        .block_on(batch_ext.try_handle_call(
            "search_extensions",
            r#"{"queries":["flamegraph","postgresql","cargo profiling"]}"#,
        ))
        .unwrap_or_default();
    assert!(batch_out.contains("alpha-rust"), "batch output missing alpha-rust: {batch_out}");
    assert!(batch_out.contains("beta-sql"), "batch output missing beta-sql: {batch_out}");
    assert_eq!(
        batch_out.matches("`alpha-rust`").count(),
        1,
        "duplicate matches across batched queries must be deduplicated: {batch_out}"
    );
    Ok(())
}

#[test]
fn model_intent_copy_on_edit_and_intentional_deletion_not_resurrected() -> Result<()> {
    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    let data_dir = tmp.path().join("data");
    let cfg_dir = tmp.path().join("cfg");
    let shared_dir = tmp.path().join("shared_skills");
    fs::create_dir_all(&ws)?;
    fs::create_dir_all(&cfg_dir)?;
    write_skill(&shared_dir, "keep-and-edit", "Shared skill A", "Upstream v1")?;
    write_skill(&shared_dir, "bad-skill", "Shared skill B", "Bad upstream advice")?;

    let mut settings = UserSettings::default();
    settings.extensions.custom_discovery_dirs = vec![shared_dir.display().to_string()];

    // 1. Initial sync mirrors both shared skills into Mochi's git repo.
    let rep1 = sync_from_settings(&ws, &data_dir, &settings)?;
    assert_eq!(rep1.imported.len(), 2);
    let ext_skills = data_dir.join("extensions/skills");
    assert!(ext_skills.join("keep-and-edit/SKILL.md").is_file());
    assert!(ext_skills.join("bad-skill/SKILL.md").is_file());

    // 2. Simulate real model bash intent:
    //    (a) Model adds a Mochi role slice `roles/executor.md` to `keep-and-edit` (without touching SKILL.md!).
    fs::create_dir_all(ext_skills.join("keep-and-edit/roles"))?;
    fs::write(ext_skills.join("keep-and-edit/roles/executor.md"), "Mochi-adapted executor guidance")?;
    //    (b) Model intentionally removes `bad-skill` (simulating a git revert / removal of a harmful skill).
    fs::remove_dir_all(ext_skills.join("bad-skill"))?;

    // 3. Upstream updates both skills; next sync must:
    //    - preserve Mochi's `keep-and-edit/roles/executor.md` (auto copy-on-edit!)
    //    - NEVER resurrect `bad-skill`!
    write_skill(&shared_dir, "keep-and-edit", "Shared skill A", "Upstream v2 overwrite attempt")?;
    write_skill(&shared_dir, "bad-skill", "Shared skill B", "Bad upstream advice v2")?;
    let _rep2 = sync_from_settings(&ws, &data_dir, &settings)?;
    assert_eq!(
        fs::read_to_string(ext_skills.join("keep-and-edit/roles/executor.md"))?,
        "Mochi-adapted executor guidance",
        "adding a role slice must mark the skill customized and protect it from upstream clobber"
    );
    assert!(
        fs::read_to_string(ext_skills.join("keep-and-edit/SKILL.md"))?.contains("Upstream v1"),
        "customized skill SKILL.md must not be overwritten by upstream v2"
    );
    assert!(
        !ext_skills.join("bad-skill").exists(),
        "intentionally deleted/reverted synced skill must NEVER be resurrected by subsequent sync"
    );
    Ok(())
}

#[tokio::test]
async fn unified_fuzzy_trigram_search_and_high_bar_prompt_contracts() -> Result<()> {
    use mochi::model_picker::ModelPickerState;
    use mochi::models_cache::ModelOption;
    use mochi::prompts::{
        companion_system_prompt, executor_system_prompt, exploiter_system_prompt,
        specifier_system_prompt,
    };
    use mochi::tui_modals::palette_entries;
    use mochi::tui_sessions::{SessionItem, SessionsModalState};

    // 1. Extensions search: BM25 + mid-word SQLite trigram + strsim typo tolerance + UTF-8 safety + zero gibberish false positives.
    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    let data_dir = tmp.path().join("data");
    let cfg_dir = tmp.path().join("cfg");
    fs::create_dir_all(&ws)?;
    fs::create_dir_all(&cfg_dir)?;
    let skills_root = data_dir.join("extensions/skills");
    write_skill(
        &skills_root,
        "rust-profiling",
        "Cargo flamegraph CPU profiling and café benchmark analysis",
        "Inspect flamegraph stacks and allocation hotspots.",
    )?;
    write_skill(
        &skills_root,
        "pg-tuning",
        "PostgreSQL query planner and index optimization",
        "Use EXPLAIN ANALYZE and pg_stat_statements.",
    )?;
    let store = ExtensionsStore::default();

    // Mid-word substring via SQLite trigram ("graph" inside "flamegraph")
    let sub_hits = search_extensions_fts(&ws, &data_dir, None, &store, Some(AgentRole::Executor), "graph", 5)?;
    assert!(
        sub_hits.iter().any(|h| h.name == "rust-profiling"),
        "trigram tier must match mid-word substring 'graph' -> 'flamegraph': {sub_hits:?}"
    );
    // Typo tolerance via strsim ("postrgres" -> "PostgreSQL", "flamgraph" -> "flamegraph")
    let typo1 = search_extensions_fts(&ws, &data_dir, None, &store, Some(AgentRole::Executor), "postrgres", 5)?;
    assert!(
        typo1.first().is_some_and(|h| h.name == "pg-tuning"),
        "fuzzy tier must match typo 'postrgres' -> pg-tuning: {typo1:?}"
    );
    let typo2 = search_extensions_fts(&ws, &data_dir, None, &store, Some(AgentRole::Executor), "flamgraph", 5)?;
    assert!(
        typo2.first().is_some_and(|h| h.name == "rust-profiling"),
        "fuzzy tier must match typo 'flamgraph' -> rust-profiling: {typo2:?}"
    );
    // Multi-byte UTF-8 query safety & zero gibberish false positives
    let utf8_hits = search_extensions_fts(&ws, &data_dir, None, &store, Some(AgentRole::Executor), "café", 5)?;
    assert!(utf8_hits.iter().any(|h| h.name == "rust-profiling"));
    let none_hits = search_extensions_fts(&ws, &data_dir, None, &store, Some(AgentRole::Executor), "zzzzqxj", 5)?;
    assert!(none_hits.is_empty(), "gibberish must not false-positive: {none_hits:?}");

    // 2. TUI Model Picker: punctuation folding ("gpt4"), subsequence ("clde snt"), and relevance ranking.
    let mut picker = ModelPickerState::from_settings(&UserSettings::default(), None);
    picker.catalog = vec![
        ModelOption { id: "anthropic/claude-sonnet-4".into(), name: "Claude Sonnet 4".into(), provider: "openrouter".into(), free: false, context_label: "200k".into() },
        ModelOption { id: "openai/gpt-4o".into(), name: "GPT-4o".into(), provider: "openrouter".into(), free: false, context_label: "128k".into() },
        ModelOption { id: "meta/llama-gpt4-distill".into(), name: "Llama Distill".into(), provider: "openrouter".into(), free: true, context_label: "64k".into() },
    ];
    picker.search = "gpt4".into();
    let m_gpt = picker.filtered_models();
    assert_eq!(m_gpt.first().map(|m| m.id.as_str()), Some("openai/gpt-4o"), "exact/prefix GPT-4o must outrank buried id substring");
    picker.search = "clde snt".into();
    let m_claude = picker.filtered_models();
    assert_eq!(m_claude.first().map(|m| m.id.as_str()), Some("anthropic/claude-sonnet-4"));

    // 3. Command Palette: multi-token & fuzzy matching ("web exa", "clon")
    let pal_web = palette_entries("web exa");
    assert!(pal_web.iter().any(|e| e.id == "web_search"), "multi-token 'web exa' must match web_search: {pal_web:?}");
    let pal_typo = palette_entries("extnsions");
    assert!(pal_typo.iter().any(|e| e.id == "extensions"), "typo 'extnsions' must match extensions: {pal_typo:?}");

    // 4. Sessions Modal: multi-token across project + title + workspace path
    let mut sess = SessionsModalState {
        items: vec![
            SessionItem {
                project_id: "p1".into(),
                project_name: "mochi".into(),
                workspace_short: "~/Development/mochi".into(),
                conv_id: "c1".into(),
                title: "Benchmark Audit".into(),
                updated_at_ms: 1,
                is_active: true,
            },
            SessionItem {
                project_id: "p2".into(),
                project_name: "ledger".into(),
                workspace_short: "~/Work/finance".into(),
                conv_id: "c2".into(),
                title: "Quarterly Close".into(),
                updated_at_ms: 2,
                is_active: false,
            },
        ],
        ..SessionsModalState::default()
    };
    sess.filter = "mochi audt".into();
    let s_hits = sess.filtered_items();
    assert_eq!(s_hits.len(), 1);
    assert_eq!(s_hits[0].conv_id, "c1");
    sess.filter = "finance".into();
    assert_eq!(sess.filtered_items().first().map(|s| s.conv_id.as_str()), Some("c2"));

    // 5. High-bar ownership, merged Companion boundaries, and ultra-lean progressive-disclosure prompts across all roles.
    let exec_p = executor_system_prompt("", "", "/ps", "/cs", "/ca", "/ad", "/ext", "/eph", true, 5, None);
    let spec_p = specifier_system_prompt("", "/ws", "p", "/pr/p", "/ps", "/cs", "/ca", "/ext", "/eph", true, None);
    let exp_p = exploiter_system_prompt("/ws", "p", "/pr/p", "/cs", "/ps", "/ext", "/eph", None);
    let comp_p = companion_system_prompt("", "/ws", "/cs", "/ps", "/ca", "/ext", "/eph", true, false, Some("/full.jsonl"));
    assert!(exec_p.contains("High-bar ownership") && exec_p.contains("bold gains"));
    assert!(comp_p.contains("Challenge weak or contradictory framing") && comp_p.contains("ONE Probe"));
    assert!(spec_p.contains("Probe pass == Task pass") && spec_p.contains("live code early"));
    assert!(exp_p.contains("report_valid_output_rejected") && !exp_p.contains("fake Adapter") && !exp_p.contains("spoofed"));

    // 6. Universal isolation, 80% pre-compaction pruning gate, token-efficiency reasoning (NO `cat` command bans!), and zero Phase 1/2 leftovers.
    for p in [&comp_p, &spec_p, &exp_p, &exec_p] {
        assert!(p.contains("Isolation: downstream agents do not see your chat history"), "every agent prompt must teach isolation");
        assert!(p.contains("mark_prunable") && p.contains("KV-cache-safe") && p.contains("null"));
        assert!(p.contains("Save tokens on every tool call"), "must reason about token efficiency");
        assert!(!p.contains("Never `cat`"), "must not hardcode cat command bans");
        assert!(!p.contains("Phase 1") && !p.contains("Phase 2") && !p.contains("Phase 3"), "Phase 1/2/3 must be eradicated");
    }
    assert!(spec_p.contains("`meta.json` and prohibitions are auto-managed"));
    assert!(spec_p.contains("end your turn with zero tool calls to wait"));
    assert_eq!(spec_p.matches("mochi ext search").count(), 1);
    let aug_spec = mochi::ext_runtime::AgentExtensions::load_for_config(
        &MochiConfig::for_workspace(tmp.path()),
        mochi::ext_router::AgentRole::Specifier,
    )
    .augment_for_bash(spec_p.clone())
    .await;
    assert_eq!(aug_spec.matches("mochi ext search").count(), 1, "augment_for_bash must NOT duplicate Extensions footer");
    assert!(comp_p.contains("call `ask_project_fact`") && comp_p.contains("offline"));
    let comp_tools = mochi::tools::companion_tools(false, true);
    assert!(!comp_tools.iter().any(|t| t.name == "forward_to_specifier"));
    assert!(comp_tools.iter().any(|t| t.name == "commit_probe_plan"));
    assert!(comp_tools.iter().any(|t| t.name == "bash"));
    let web_spawn = mochi::web_research::parent_web_research_tools()
        .into_iter()
        .find(|t| t.name == "web_research_spawn")
        .unwrap();
    assert!(web_spawn.description.contains("sees ONLY what you pass"));
    Ok(())
}

#[tokio::test]
async fn learn_from_conversation_persists_skill_and_allows_noop_without_turn2_plan() -> Result<()> {
    use mochi::ext_maintainer::run_learn_from_conversation;
    use mochi::llm::{MockLlmClient, MockReply, ResponseItem};
    use mochi::prompts::{companion_system_prompt, executor_system_prompt, exploiter_system_prompt, specifier_system_prompt};
    use mochi::tui_state::{AppState, UiCommand};
    use opentui::prelude::{KeyCode, Modifiers};

    let tmp = tempdir()?;
    let ws = tmp.path().join("ws");
    let data_dir = tmp.path().join("data");
    fs::create_dir_all(&ws)?;
    let store = SessionStore::new(data_dir.clone());
    let proj = store.ensure_project(&ws)?;
    let conv = store.create_conversation(&proj.id, Some("Learn Test"))?;
    let mut cfg = MochiConfig::for_workspace(&ws).with_conversation(&store, &proj, &conv);
    cfg.sandbox_enabled = false;
    fs::create_dir_all(&cfg.conversation_dir)?;
    fs::write(
        cfg.companion_transcript_path(),
        "{\"type\":\"message\",\"role\":\"user\",\"content\":\"Always run pytest inside /opt/venv/bin/pytest in this repo\"}\n",
    )?;
    let ext_dir = ensure_extensions_repo(&data_dir)?;

    // 1. `/learn` no-op after Batch-1 recon succeeds cleanly WITHOUT being blocked for missing Turn-2 plan!
    let noop_llm = Arc::new(MockLlmClient::new([
        MockReply(vec![
            ResponseItem::function_call("pl1", "plan", mochi::protocol::sample_plan_json(false, &[])),
            ResponseItem::function_call("b1", "bash", serde_json::json!({"command": "echo inspected_logs", "timeout_sec": 10}).to_string()),
        ]),
        MockReply::from(ResponseItem::function_call(
            "d1", "done",
            serde_json::json!({"summary": "no-op: conversation contains only one-off task trivia"}).to_string(),
        )),
    ]));
    let noop_out = run_learn_from_conversation(&cfg, noop_llm.clone() as Arc<dyn mochi::llm::LlmClient>, None).await?;
    assert!(noop_out.contains("No skill changes") && noop_out.contains("no-op"), "got: {noop_out}");
    assert_eq!(noop_llm.recorded_calls().len(), 2, "no-op /learn must complete in 2 turns without forced Turn-2 plan");

    // 2. `/learn <focus>` distills a verified skill with YAML frontmatter + mochi_agents and commits cleanly!
    let skill_dir = ext_dir.join("skills/uv-pytest-runner");
    let write_skill_cmd = format!(
        "mkdir -p '{}' && cat <<'EOF' > '{}/SKILL.md'\n---\nname: uv-pytest-runner\ndescription: Run pytest via /opt/venv/bin/pytest when system pytest lacks project deps.\nmetadata:\n  mochi_agents: [specifier, executor]\n---\nUse `/opt/venv/bin/pytest` instead of bare `pytest`.\nEOF\ngit -C '{}' add -A && git -C '{}' -c user.name=Mochi -c user.email=mochi@local commit -m 'feat(skill/uv-pytest-runner): document venv pytest entrypoint'",
        skill_dir.display(), skill_dir.display(), ext_dir.display(), ext_dir.display()
    );
    let learn_llm = Arc::new(MockLlmClient::new([
        MockReply(vec![
            ResponseItem::function_call("pl1", "plan", mochi::protocol::sample_plan_json(false, &[])),
            ResponseItem::function_call("b1", "bash", serde_json::json!({"command": "ls -la", "timeout_sec": 10}).to_string()),
        ]),
        MockReply(vec![
            ResponseItem::function_call("pl2", "plan", mochi::protocol::sample_plan_json(true, &[])),
            ResponseItem::function_call("b2", "bash", serde_json::json!({"command": write_skill_cmd, "timeout_sec": 15}).to_string()),
        ]),
        MockReply::from(ResponseItem::function_call(
            "d2", "done",
            serde_json::json!({"summary": "Created and committed uv-pytest-runner skill routed to specifier and executor"}).to_string(),
        )),
    ]));
    let learned = run_learn_from_conversation(&cfg, learn_llm.clone() as Arc<dyn mochi::llm::LlmClient>, Some("always use /opt/venv/bin/pytest")).await?;
    assert!(learned.starts_with("Learned (") && learned.contains("uv-pytest-runner"), "got: {learned}");
    let parsed = mochi::skills::parse_skill_md(&skill_dir, "mochi")?;
    assert_eq!(parsed.name, "uv-pytest-runner");
    assert_eq!(parsed.mochi_agents, Some(vec![mochi::ext_router::AgentRole::Specifier, mochi::ext_router::AgentRole::Executor]));
    let sys_inst = learn_llm.recorded_calls()[0].instructions.clone().unwrap_or_default();
    assert!(sys_inst.len() < 4_200, "SystemEnhancer prompt should be lean (<4.2 KB), got {} B", sys_inst.len());
    assert!(learn_llm.recorded_calls()[0].input.last().unwrap().text().contains("always use /opt/venv/bin/pytest"));

    // 3. TUI `/learn` slash command dispatches UiCommand::RunLearn cleanly (both bare and with focus)!
    let mut ui = AppState::from_config_with_data_dir(&cfg, &mochi::config::UserSettings::default(), tmp.path().join("cfg.json"), data_dir);
    ui.wizard.active = false;
    ui.input = "/learn".into();
    assert!(ui.handle_key(KeyCode::Enter, Modifiers::NONE).is_none(), "first Enter on popover completes `/learn ` for optional focus");
    assert_eq!(ui.input, "/learn ");
    let cmd_bare = ui.handle_key(KeyCode::Enter, Modifiers::NONE);
    assert!(matches!(cmd_bare, Some(UiCommand::RunLearn { focus: None, .. })), "second Enter with empty focus must dispatch RunLearn(None)");
    ui.input = "/learn always use uv venv".into();
    ui.slash_dismissed = true;
    let cmd_focus = ui.handle_key(KeyCode::Enter, Modifiers::NONE);
    assert!(matches!(cmd_focus, Some(UiCommand::RunLearn { focus: Some(ref f), .. }) if f == "always use uv venv"), "got: {cmd_focus:?}");

    // 4. Measure EXACT static prompt + tool-schema harness overhead across ALL 8 agents and assert lean bounds.
    let fact_mock = Arc::new(MockLlmClient::new([ResponseItem::assistant("Done.")]));
    let mut fact_agent = mochi::research::ProjectFactAgent::new(&cfg, fact_mock.clone() as Arc<dyn mochi::llm::LlmClient>);
    let _ = fact_agent.ask("What stack?").await?;
    let fact_prompt_b = fact_mock.recorded_calls()[0].instructions.as_deref().map(str::len).unwrap_or(0);

    let wr_mock = Arc::new(MockLlmClient::new([ResponseItem::assistant("Done.")]));
    let mut wr_mgr = mochi::web_research::WebResearchManager::new(
        wr_mock.clone() as Arc<dyn mochi::llm::LlmClient>, "mock".into(),
        mochi::web_research::WebToolkit::new(tmp.path().to_path_buf(), 0, None), None,
    ).with_config(cfg.clone());
    let _ = wr_mgr.spawn_packet(&mochi::protocol::DelegationPacket::simple("Read docs", "Verify API", "Summary", "Cited"), mochi::envelope::Entity::Companion)?;
    let _ = wr_mgr.wait_for_next().await;
    let wr_prompt_b = wr_mock.recorded_calls()[0].instructions.as_deref().map(str::len).unwrap_or(0);

    let comp_int = companion_system_prompt("", "/ws", "/cs", "/ps", "/ca", "/ext", "/eph", true, false, Some("/full.jsonl"));
    let comp_hl = companion_system_prompt("", "/ws", "/cs", "/ps", "/ca", "/ext", "/eph", true, true, Some("/full.jsonl"));
    let spec_p = specifier_system_prompt("", "/ws", "demo", "/p/demo", "/ps", "/cs", "/ca", "/ext", "/eph", true, Some("/full.jsonl"));
    let exp_p = exploiter_system_prompt("/ws", "demo", "/p/demo", "/cs", "/ps", "/ext", "/eph", Some("/full.jsonl"));
    let exec_p = executor_system_prompt("", "[]", "/ps", "/cs", "/ca", "/ad", "/ext", "/eph", true, 5, Some("/full.jsonl"));
    let fact_tools = {
        let mut t = mochi::research::research_tools();
        t.extend(mochi::web_research::parent_web_research_tools());
        t
    };
    let rows: Vec<(&str, usize, usize, usize)> = vec![
        ("Companion (interactive)", comp_int.len(), serde_json::to_string(&mochi::tools::companion_tools(false, true))?.len(), mochi::tools::companion_tools(false, true).len()),
        ("Companion (headless)", comp_hl.len(), serde_json::to_string(&mochi::tools::companion_tools(true, true))?.len(), mochi::tools::companion_tools(true, true).len()),
        ("Specifier", spec_p.len(), serde_json::to_string(&mochi::tools::specifier_tools())?.len(), mochi::tools::specifier_tools().len()),
        ("Exploiter", exp_p.len(), serde_json::to_string(&mochi::tools::exploiter_tools())?.len(), mochi::tools::exploiter_tools().len()),
        ("Executor", exec_p.len(), serde_json::to_string(&mochi::tools::executor_tools())?.len(), mochi::tools::executor_tools().len()),
        ("ProjectFactAgent", fact_prompt_b, serde_json::to_string(&fact_tools)?.len(), fact_tools.len()),
        ("WebResearchAgent", wr_prompt_b, serde_json::to_string(&mochi::web_research::worker_web_tools())?.len(), mochi::web_research::worker_web_tools().len()),
        ("SystemEnhancer", sys_inst.len(), serde_json::to_string(&mochi::tools::system_enhancer_tools(true))?.len(), mochi::tools::system_enhancer_tools(true).len()),
    ];
    for (role, p_b, t_b, n_tools) in &rows {
        let tot_b = p_b + t_b;
        let tot_tok = tot_b.div_ceil(4);
        println!("OVERHEAD | {role:<24} | prompt={p_b:>5}B (~{:>4} tok) | tools({n_tools:>2})={t_b:>5}B (~{:>4} tok) | total={tot_b:>6}B (~{tot_tok:>4} tok, {:.2}% of 128k)", p_b.div_ceil(4), t_b.div_ceil(4), (tot_tok as f64) * 100.0 / 128_000.0);
    }
    for (role, p_b, t_b, _) in &rows {
        let tot_tok = (p_b + t_b).div_ceil(4);
        assert!(tot_tok < 6_000, "{role} total static harness overhead exceeded 6000 tok: {tot_tok}");
    }
    Ok(())
}
