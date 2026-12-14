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
    skills::{discover_skills, discover_skills_in, exec_read_skill_for_role, format_skills_index_for},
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
    let rep1 = sync_from_settings(&ws, &data_dir, &cfg_dir, &settings)?;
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

    let rep2 = sync_from_settings(&ws, &data_dir, &cfg_dir, &settings)?;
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
    let rep3 = sync_from_settings(&ws, &data_dir, &cfg_dir, &settings)?;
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
    let _ = ensure_extensions_repo(&data_dir, None)?;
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

    // Single universal FTS5 prompt is 100% static (exact byte equality at 0 vs 40 skills -> KV-cache safe!).
    let p_empty = format_skills_index_for(&[], &store, AgentRole::Executor, true);
    let p_forty = format_skills_index_for(&discovered, &store, AgentRole::Executor, true);
    assert_eq!(p_empty, p_forty, "system prompt must remain 100% static regardless of extension count");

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
    if detect_sandbox_backend() != SandboxBackend::Procage {
        eprintln!("SKIP: procage backend unavailable in nested sandbox");
        return Ok(());
    }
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
    let _ = ensure_extensions_repo(&data_dir, Some(&cfg_dir))?;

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
    cfg.sandbox_enabled = detect_sandbox_backend() == SandboxBackend::Procage;
    let ext_dir = ensure_extensions_repo(&data_dir, None)?;
    let eph_dir = cfg.ephemeral_extensions_dir();
    write_skill(&eph_dir.join("skills"), "csv-reconcile", "Reconcile financial CSVs", "Verified pattern")?;

    // 1. Unverified failed run with no used extensions -> NEVER triggers evolution!
    let failed_unused = PostTaskEvolutionTrigger {
        probes_passed: false,
        summary: "failed".into(),
        exploiter_rounds: 0,
        appeal_count: 1,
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
        vec![ResponseItem::FunctionCall {
            call_id: "c1".into(),
            name: "bash".into(),
            arguments: json!({
                "command": "cp -R \"$MOCHI_EPHEMERAL_EXTENSIONS_DIR/skills/csv-reconcile\" \"$MOCHI_EXTENSIONS_DIR/skills/csv-reconcile\" && git -C \"$MOCHI_EXTENSIONS_DIR\" add -A && git -C \"$MOCHI_EXTENSIONS_DIR\" commit -m 'feat(skill/csv-reconcile): promote verified CSV workflow'",
                "timeout_sec": 30
            })
            .to_string(),
        }],
        vec![ResponseItem::FunctionCall {
            call_id: "c2".into(),
            name: "done".into(),
            arguments: json!({"summary": "Promoted verified csv-reconcile skill."}).to_string(),
        }],
    ]));
    let pass_trigger = PostTaskEvolutionTrigger {
        probes_passed: true,
        summary: "All probes passed".into(),
        exploiter_rounds: 1,
        appeal_count: 0,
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
        vec![ResponseItem::FunctionCall {
            call_id: "r1".into(),
            name: "bash".into(),
            arguments: json!({
                "command": "git -C \"$MOCHI_EXTENSIONS_DIR\" revert --no-edit HEAD",
                "timeout_sec": 30
            })
            .to_string(),
        }],
        vec![ResponseItem::FunctionCall {
            call_id: "r2".into(),
            name: "done".into(),
            arguments: json!({"summary": "Reverted regressive csv-reconcile commit."}).to_string(),
        }],
    ]));
    let reg_trigger = PostTaskEvolutionTrigger {
        probes_passed: false,
        summary: "Probe failed after following csv-reconcile".into(),
        exploiter_rounds: 0,
        appeal_count: 0,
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
            std::thread::spawn(move || ensure_extensions_repo(&dd, None))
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
