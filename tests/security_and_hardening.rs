use anyhow::Result;
use mochi::{
    config::{MochiConfig, UserSettings},
    executor::ExecutorEvent,
    ledger::LivingLedger,
    llm::ResponseItem,
    mcp_config::{CachedMcpTool, is_tool_read_only},
    media::{read_verified_local_image_data_url, resolve_media_abs_path},
    plugins::remove_plugin,
    sandbox::PermissionDecision,
    setup::uninstall_dirs,
    skills::{SkillEntry, exec_read_skill},
    transcript::Transcript,
    tui_modals::PendingPermissionView,
    tui_state::{AppState, UiUpdate},
    tui_views::MochiUi,
    web_fetch::WebFetcher,
};
use opentui::prelude::AppOptions;
use opentui::testing::TestApp;
use serde_json::json;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use tempfile::tempdir;

#[tokio::test]
async fn ssrf_blocks_loopback_ipv6_mapped_and_redirect_hops() -> Result<()> {
    let fetcher = WebFetcher::new(4096, false);

    // Direct loopback / IPv6 loopback / IPv4-mapped IPv6 loopback must all fail closed.
    for url in [
        "http://127.0.0.1:80/admin",
        "http://[::1]:80/admin",
        "http://[::ffff:127.0.0.1]:80/admin",
        "http://169.254.169.254/latest/meta-data/",
        "file:///etc/passwd",
    ] {
        assert!(
            fetcher.fetch(url).await.is_err(),
            "SSRF guard must block {url}"
        );
    }

    // Even when an initial server responds with a 302 redirect to loopback, the redirect hop must be blocked.
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    tokio::spawn(async move {
        if let Ok((mut sock, _)) = listener.accept().await {
            let mut buf = [0u8; 1024];
            let _ = sock.read(&mut buf).await;
            let resp = "HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:1/secret\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            let _ = sock.write_all(resp.as_bytes()).await;
        }
    });
    // Localhost fetch is blocked right at the first hop when allow_private_net=false.
    let err = fetcher.fetch(&format!("http://{addr}/redir")).await.unwrap_err().to_string();
    assert!(
        err.to_ascii_lowercase().contains("blocked") || err.to_ascii_lowercase().contains("private") || err.to_ascii_lowercase().contains("loopback"),
        "unexpected SSRF error: {err}"
    );
    Ok(())
}

#[test]
fn media_rejects_traversal_non_hex_and_non_image_host_files() -> Result<()> {
    let dir = tempdir()?;
    let data_dir = dir.path().join("data");
    let media_dir = data_dir.join("media");
    fs::create_dir_all(&media_dir)?;

    // Invalid / escaping references must fail closed.
    assert!(resolve_media_abs_path(&data_dir, "../etc/passwd").is_none());
    assert!(resolve_media_abs_path(&data_dir, "/etc/passwd").is_none());
    assert!(resolve_media_abs_path(&data_dir, "media/not-a-64-hex-digest.png").is_none());
    assert!(resolve_media_abs_path(&data_dir, "media/../../../../etc/passwd").is_none());

    // Genuine 64-hex media file inside data_dir/media resolves cleanly.
    let hex64 = "a".repeat(64);
    let good_rel = format!("media/{hex64}.png");
    let good_abs = data_dir.join(&good_rel);
    // Minimal valid 1x1 PNG bytes
    let png_1x1: &[u8] = &[
        0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52,
        0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00, 0x90, 0x77, 0x53,
        0xDE, 0x00, 0x00, 0x00, 0x0C, 0x49, 0x44, 0x41, 0x54, 0x08, 0xD7, 0x63, 0xF8, 0xCF, 0xC0, 0x00,
        0x00, 0x03, 0x01, 0x01, 0x00, 0x18, 0xDD, 0x8D, 0xB0, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4E,
        0x44, 0xAE, 0x42, 0x60, 0x82,
    ];
    fs::write(&good_abs, png_1x1)?;
    assert_eq!(resolve_media_abs_path(&data_dir, &good_rel), Some(fs::canonicalize(&good_abs)?));

    // Verified image reader rejects arbitrary text files & fake .png masquerading non-image bytes.
    let secret = dir.path().join("secret.txt");
    fs::write(&secret, "top secret")?;
    assert!(read_verified_local_image_data_url(secret.to_str().unwrap()).is_none());

    let fake_png = dir.path().join("fake.png");
    fs::write(&fake_png, b"definitely not a png file")?;
    assert!(read_verified_local_image_data_url(fake_png.to_str().unwrap()).is_none());

    // Genuine 1x1 PNG succeeds with data:image/png;base64,...
    let data_url = read_verified_local_image_data_url(good_abs.to_str().unwrap()).expect("valid PNG should pass");
    assert!(data_url.starts_with("data:image/png;base64,"));
    Ok(())
}

#[test]
fn plugins_skills_and_mcp_fail_closed_on_traversal_symlinks_and_missing_annotations() -> Result<()> {
    let dir = tempdir()?;
    let cfg_dir = dir.path().join("cfg");
    let data_dir = dir.path().join("data");
    fs::create_dir_all(&cfg_dir)?;
    fs::create_dir_all(&data_dir)?;

    // 1) Plugin traversal name rejected
    assert!(remove_plugin("../escape", &cfg_dir, &data_dir).is_err());
    assert!(remove_plugin("foo/bar", &cfg_dir, &data_dir).is_err());

    // 2) Skill symlink escape blocked
    #[cfg(unix)]
    {
        let outside = dir.path().join("outside_secret.txt");
        fs::write(&outside, "SECRET_DATA")?;
        let skill_dir = data_dir.join("skills").join("demo-skill");
        fs::create_dir_all(&skill_dir)?;
        std::os::unix::fs::symlink(&outside, skill_dir.join("leak.md"))?;
        let skills = vec![SkillEntry {
            name: "demo-skill".into(),
            description: "demo".into(),
            license: None,
            compatibility: None,
            allowed_tools: Vec::new(),
            mochi_agents: None,
            dir: skill_dir,
            source: "user".into(),
            has_scripts: false,
        }];
        let res = exec_read_skill(&skills, "demo-skill", Some("leak.md"));
        assert!(res.contains("symlink escape blocked"), "expected symlink block, got: {res}");
        assert!(!res.contains("SECRET_DATA"));
    }

    // 3) MCP read-only check fails closed when read_only_hint is missing (None) or false
    let mk = |ro: Option<bool>| CachedMcpTool {
        name: "query".into(),
        description: "desc".into(),
        input_schema: json!({}),
        read_only_hint: ro,
        destructive_hint: None,
    };
    assert!(!is_tool_read_only(&mk(None)), "missing read_only_hint must fail closed");
    assert!(!is_tool_read_only(&mk(Some(false))));
    assert!(is_tool_read_only(&mk(Some(true))));
    Ok(())
}

#[test]
fn transcript_recovers_from_corrupt_trailing_line() -> Result<()> {
    let dir = tempdir()?;
    let path = dir.path().join("transcript.jsonl");
    let mut t = Transcript::load_or_new("system", Some(path.clone()))?;
    t.push(ResponseItem::user("first valid turn"))?;
    t.push(ResponseItem::assistant("second valid turn"))?;
    drop(t);

    // Simulate a crash mid-write leaving a truncated JSON line at EOF
    use std::io::Write;
    let mut f = fs::OpenOptions::new().append(true).open(&path)?;
    f.write_all(b"{\"type\":\"message\",\"role\":\"user\",\"content\":\"trun")?;
    f.flush()?;
    drop(f);

    let recovered = Transcript::load_or_new("system", Some(path))?;
    // System instructions item + 2 valid user/assistant turns = 3 items (truncated trailing line skipped)
    assert_eq!(recovered.items.len(), 3, "must recover system prompt + all prior valid turns");
    Ok(())
}

#[test]
fn tui_queues_permissions_fifo_renders_over_200_feed_events_and_scopes_conversations() -> Result<()> {
    let dir = tempdir()?;
    let cfg_path = dir.path().join("config.json");
    let data_dir = dir.path().join("data");
    let settings = UserSettings::default();
    let mut cfg = MochiConfig::for_workspace(dir.path());
    cfg.conversation_id = Some("conv-1".into());
    let mut st = AppState::from_config_with_data_dir(&cfg, &settings, cfg_path, data_dir);
    st.wizard.active = false;

    // 1) FIFO concurrent permission queue: second permission must NOT overwrite the first!
    st.apply_update(UiUpdate::PermissionNeeded(PendingPermissionView {
        paths: vec![PathBuf::from("/tmp/a")],
        command: "cmd-first".into(),
        reason: "first".into(),
    }));
    st.apply_update(UiUpdate::PermissionNeeded(PendingPermissionView {
        paths: vec![PathBuf::from("/tmp/b")],
        command: "cmd-second".into(),
        reason: "second".into(),
    }));
    assert_eq!(st.pending_permission.as_ref().unwrap().command, "cmd-first");
    assert_eq!(st.pending_permissions.len(), 1);
    let _ = st.decide_permission(PermissionDecision::AllowOnce);
    assert_eq!(st.pending_permission.as_ref().unwrap().command, "cmd-second");
    assert!(st.pending_permissions.is_empty());
    let _ = st.decide_permission(PermissionDecision::Deny);
    assert!(st.pending_permission.is_none());

    // 2) Conversation scoping: stale Scoped update for conv-old must be dropped; matching conv-1 applied!
    let before = st.chat_history.len();
    st.apply_update(UiUpdate::Scoped {
        conv_id: "conv-old".into(),
        inner: Box::new(UiUpdate::ChatLine("Comp: stale leak".into())),
    });
    assert_eq!(st.chat_history.len(), before);
    st.apply_update(UiUpdate::Scoped {
        conv_id: "conv-1".into(),
        inner: Box::new(UiUpdate::ChatLine("Comp: fresh msg".into())),
    });
    assert_eq!(st.chat_history.len(), before + 1);

    // 3) Switching conversations increments chat_epoch even if new chat has MORE lines than old
    let old_epoch = st.chat_epoch;
    let mut cfg2 = cfg.clone();
    cfg2.conversation_id = Some("conv-2".into());
    st.apply_update(UiUpdate::ConversationLoaded {
        config: Box::new(cfg2),
        chat_lines: vec!["User: a".into(), "Comp: b".into(), "User: c".into(), "Comp: d".into()],
        ledger: LivingLedger::default(),
    });
    assert_eq!(st.chat_epoch, old_epoch + 1);

    // 4) >200 feed events keep advancing feed_seq & render cleanly via MochiUi without freezing!
    let app = TestApp::with_options(120, 36, AppOptions::default().with_theme(st.theme.to_opentui_theme()));
    let ui = MochiUi::build(&app, &st.theme);
    st.view = mochi::tui_state::ActiveView::Probes;
    for i in 0..235 {
        st.apply_update(UiUpdate::ExecEvent(ExecutorEvent::BashExecuted {
            command: format!("echo step-{i}"),
            exit_code: Some(0),
            timed_out: false,
        }));
        if i == 205 || i == 234 {
            ui.sync(&st);
        }
    }
    assert_eq!(st.executor_feed.len(), 200);
    assert!(st.executor_feed.last().unwrap().contains("step-234"));
    let rendered = app.render().text();
    assert!(rendered.contains("step-234"), "feed should continue rendering events past 200:\n{rendered}");
    Ok(())
}

#[test]
fn default_uninstall_preserves_config_and_data_dirs() -> Result<()> {
    let dir = tempdir()?;
    let cfg_dir = dir.path().join("cfg");
    let data_dir = dir.path().join("data");
    fs::create_dir_all(&cfg_dir)?;
    fs::create_dir_all(&data_dir)?;
    fs::write(cfg_dir.join("config.json"), "{}")?;
    fs::write(data_dir.join("rag.db"), "db")?;

    // Default uninstall (delete_models=false, delete_data=false) must NOT delete user config/data!
    let _ = uninstall_dirs(&cfg_dir, &data_dir, false, false, false)?;
    assert!(cfg_dir.join("config.json").is_file(), "default uninstall must keep config.json");
    assert!(data_dir.join("rag.db").is_file(), "default uninstall must keep rag.db");

    // Explicit delete_data=true removes both cleanly
    let _ = uninstall_dirs(&cfg_dir, &data_dir, false, true, true)?;
    assert!(!cfg_dir.exists());
    assert!(!data_dir.exists());
    Ok(())
}

#[test]
fn python_clone_trainer_survives_corrupt_jsonl_and_resumes_existing_mlx_adapter() -> Result<()> {
    let dir = tempdir()?;
    let jsonl = dir.path().join("clone_training.jsonl");
    let valid_row = json!({
        "source": "companion_qa",
        "messages": [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"}
        ]
    });
    fs::write(&jsonl, format!("{valid_row}\n{{\"corrupt_truncated\": true\n"))?;

    let adapter_dir = dir.path().join("adapters");
    fs::create_dir_all(&adapter_dir)?;
    fs::write(adapter_dir.join("adapters.safetensors"), b"weights")?;

    let script = format!(
        r#"
import importlib.util, pathlib, sys
spec = importlib.util.spec_from_file_location("train_clone", {script_path:?})
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
rows = mod.load_jsonl_messages(pathlib.Path({jsonl:?}))
assert len(rows) == 1, f"expected 1 surviving row, got {{len(rows)}}"
found = mod.find_existing_mlx_adapter(pathlib.Path({adapter_dir:?}))
assert found is not None and found.name == "adapters.safetensors", f"adapter resume missing: {{found}}"
print("PYTHON_CLONE_OK")
"#,
        script_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("clone/train_clone.py"),
        jsonl = jsonl,
        adapter_dir = adapter_dir,
    );
    let out = Command::new("python3").args(["-c", &script]).output()?;
    assert!(
        out.status.success() && String::from_utf8_lossy(&out.stdout).contains("PYTHON_CLONE_OK"),
        "python clone test failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    Ok(())
}
