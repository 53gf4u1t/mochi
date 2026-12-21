use anyhow::Result;
use mochi::{
    cache::SpecCache,
    ledger::{ProbeMeta, save_probe_meta},
    probe::{JudgeOutcome, ProbeReport, RequestOutcome, SubjectiveEvaluator},
    probe_runner::{ProbeRunner, extract_verified_output_images},
    report::{
        RunTelemetrySnapshot, WalkthroughInput, WalkthroughVerdict, export_walkthrough,
        format_chat_completion_card, generate_and_save_walkthrough, list_walkthroughs,
        load_latest_walkthrough, load_walkthrough, render_walkthrough_terminal,
        verify_walkthrough_live,
    },
    rust_probe::load_rust_probe_caged,
};
use serde_json::json;
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};
use tempfile::tempdir_in;

fn make_temp_dir() -> Result<tempfile::TempDir> {
    let base = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    fs::create_dir_all(&base)?;
    Ok(tempdir_in(&base)?)
}

fn write_valid_png(path: &Path, width: u32, height: u32) -> Result<Vec<u8>> {
    let img = image::RgbaImage::from_pixel(width, height, image::Rgba([203, 166, 247, 255]));
    img.save_with_format(path, image::ImageFormat::Png)?;
    Ok(fs::read(path)?)
}

fn git_cmd(dir: &Path, args: &[&str]) -> Result<String> {
    let out = Command::new("git")
        .args(args)
        .current_dir(dir)
        .env("GIT_TERMINAL_PROMPT", "0")
        .output()?;
    if !out.status.success() {
        anyhow::bail!(
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn init_git_repo(ws: &Path) -> Result<()> {
    git_cmd(ws, &["init"])?;
    git_cmd(ws, &["config", "user.email", "mochi-test@example.com"])?;
    git_cmd(ws, &["config", "user.name", "Mochi Test"])?;
    fs::write(ws.join("app.txt"), "state=v1\nline=one\n")?;
    git_cmd(ws, &["add", "app.txt"])?;
    git_cmd(ws, &["commit", "-m", "initial commit"])?;
    Ok(())
}

fn write_visual_probe(probes_dir: &Path, slug: &str) -> Result<PathBuf> {
    let dir = probes_dir.join(slug);
    fs::create_dir_all(dir.join("public"))?;
    fs::create_dir_all(dir.join("private"))?;

    save_probe_meta(
        &dir,
        &ProbeMeta {
            id: slug.to_string(),
            summary: "Verify workspace state and render visual proof PNG".into(),
            rationale: "Ensure rendered proof artifact is archived and verified".into(),
            context: "End-to-end walkthrough integration test".into(),
            stake: 8,
            constraints: vec!["No report files inside workspace".into()],
            baseline_already_passing: false,
        },
    )?;

    let rs = format!(
        r####"use std::io::{{self, Read}};
fn main() {{
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--describe") {{
        println!("{{}}", r##"{{"name":"{slug}","spec_code":"observed.status == expected.status"}}"##);
        return;
    }}
    if args.get(1).map(String::as_str) == Some("--check") {{
        let mut s = String::new();
        io::stdin().read_to_string(&mut s).unwrap();
        let exp = s.split("\"expected\":{{\"status\":\"").nth(1)
            .and_then(|t| t.split('"').next()).unwrap_or("");
        let obs = s.split("\"observed\":").nth(1).unwrap_or("");
        if !exp.is_empty() && obs.contains(&format!("\"status\":\"{{exp}}\"")) {{
            println!("verified status={{exp}}");
        }} else {{
            eprintln!("expected status={{exp}}, got {{obs}}");
            std::process::exit(1);
        }}
    }}
}}
"####
    );
    fs::write(dir.join("probe.rs"), rs)?;
    fs::write(
        dir.join("public/01_render.json"),
        r#"{"action":"render","payload":{"target":"app.txt","emit_png":true},"expected":{"status":"v2_ok"},"timeout_sec":10}"#,
    )?;
    fs::write(
        dir.join("private/02_hidden_check.json"),
        r#"{"action":"check","payload":{"target":"app.txt","emit_png":false},"expected":{"status":"v2_ok"},"timeout_sec":10}"#,
    )?;

    let adapter = r#"#!/usr/bin/env python3
import json, os, struct, sys, zlib

def make_png_2x2():
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)
    ihdr = struct.pack(">IIBBBBB", 2, 2, 8, 6, 0, 0, 0)
    raw = b"".join(b"\x00" + b"\xcb\xa6\xf7\xff" * 2 for _ in range(2))
    idat = zlib.compress(raw)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")

for line in sys.stdin:
    req = json.loads(line)
    op = req.get("op")
    if op == "finalize":
        print(json.dumps({"id": req["id"], "ok": True, "output": {"done": True}}), flush=True)
        break
    if op == "cleanup":
        print(json.dumps({"id": req["id"], "ok": True, "output": {}}), flush=True)
        continue
    payload = req.get("payload") or {}
    target = payload.get("target", "app.txt")
    txt = open(target, "r", encoding="utf-8").read() if os.path.exists(target) else ""
    status = "v2_ok" if "state=v2" in txt else "stale"
    out = {"status": status}
    if payload.get("emit_png"):
        shot_rel = "render_proof.png"
        with open(shot_rel, "wb") as f:
            f.write(make_png_2x2())
        out["screenshot"] = shot_rel
    print(json.dumps({"id": req["id"], "ok": True, "output": out}), flush=True)
"#;
    fs::write(dir.join("adapter"), adapter)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(dir.join("adapter"), fs::Permissions::from_mode(0o755))?;
    }
    Ok(dir)
}

#[tokio::test]
async fn end_to_end_real_probe_git_diff_visual_proof_and_export() -> Result<()> {
    let ws_tmp = make_temp_dir()?;
    let conv_tmp = make_temp_dir()?;
    let export_tmp = make_temp_dir()?;
    let ws = ws_tmp.path();
    let conv_dir = conv_tmp.path();
    let probes_dir = conv_dir.join("probes");
    let cache_dir = conv_dir.join("spec_cache");
    let bin_dir = cache_dir.join("probe_bins");

    init_git_repo(ws)?;
    fs::write(ws.join("app.txt"), "state=v2\nline=one\nline=two\n")?;

    let probe_dir = write_visual_probe(&probes_dir, "visual_check")?;
    let spec = load_rust_probe_caged(&probe_dir, &bin_dir, None, false)?;

    // 1. Run with redact_private=true: public case captures verified PNG, private case is redacted.
    let runner_redacted = ProbeRunner::new(SpecCache::open(&cache_dir)?, ws)
        .with_probes_dir(&probes_dir)
        .with_sandbox_enabled(false)
        .with_redact_private(true);
    let r1 = runner_redacted.run(&spec, None).await?;
    assert!(r1.all_passed(), "{}", r1.format_summary());
    assert_eq!(r1.cache_hits, 0);
    assert_eq!(r1.outcomes.len(), 2);
    assert_eq!(
        r1.outcomes[0].media_paths.len(),
        1,
        "public deterministic RustCheck must attach verified output PNG"
    );
    assert!(
        r1.outcomes[1].media_paths.is_empty(),
        "redacted private case must not attach media paths"
    );

    // 2. Second run hits SpecCache and still attaches verified output images!
    let r2 = runner_redacted.run(&spec, None).await?;
    assert!(r2.all_passed());
    assert_eq!(r2.cache_hits, 2);
    assert_eq!(
        r2.outcomes[0].media_paths.len(),
        1,
        "deterministic cache hit must still attach verified output images"
    );

    // Capture workspace git status before report generation so we can prove zero workspace writes.
    let git_status_before = git_cmd(ws, &["status", "--porcelain"])?;

    let report = generate_and_save_walkthrough(WalkthroughInput {
        conv_dir: conv_dir.to_path_buf(),
        workspace: ws.to_path_buf(),
        project_id: "demo-proj".into(),
        conversation_id: "conv-1".into(),
        goal: "Upgrade app state to v2 and verify rendered output".into(),
        summary: "Updated app.txt to v2; all public and held-out private checks passed.".into(),
        escalated: false,
        failed: false,
        probes: vec![(None, r2)],
        probes_dir: Some(probes_dir.clone()),
        telemetry: RunTelemetrySnapshot {
            turns: 3,
            wall_ms: 4250,
            input_tokens: 12000,
            cached_tokens: 9600,
            cache_hit_pct: 80.0,
            output_tokens: 850,
            reasoning_tokens: 210,
            cost_usd: 0.0142,
            self_prunes: 1,
            model: "test-model".into(),
        },
        show_private_details: false,
    })
    .await?;

    // Workspace must be untouched by report generation and contain zero report files.
    let git_status_after = git_cmd(ws, &["status", "--porcelain"])?;
    assert_eq!(git_status_before, git_status_after);
    for forbidden in ["walkthrough.md", "walkthrough.html", "evidence.json", "latest.json", "reports/"] {
        assert!(
            !git_status_after.contains(forbidden),
            "report artifact '{forbidden}' leaked into workspace: {git_status_after}"
        );
    }

    // All expected files exist under <conv_dir>/reports/.
    assert_eq!(report.verdict, WalkthroughVerdict::VerifiedPass);
    assert!(report.evidence_path.is_file());
    assert!(report.markdown_path.is_file());
    assert!(report.html_path.is_file());
    assert!(conv_dir.join("reports/latest.json").is_file());
    assert!(report.report_dir.starts_with(conv_dir.join("reports")));

    // Git diff captured accurately.
    assert!(report.diff.is_git_repo);
    assert!(report.diff.head_commit.is_some());
    assert!(report.diff.stat_text.contains("app.txt"));
    let app_file = report
        .diff
        .files
        .iter()
        .find(|f| f.path == "app.txt")
        .expect("app.txt in git diff files");
    assert_eq!(app_file.insertions, Some(2));
    assert_eq!(app_file.deletions, Some(1));

    // Probe proof & archived PNG visual proof assertions.
    assert_eq!(report.probes.len(), 1);
    let pp = &report.probes[0];
    assert!(pp.all_passed);
    assert_eq!(pp.public_passed, 1);
    assert_eq!(pp.public_total, 1);
    assert_eq!(pp.private_passed, 1);
    assert_eq!(pp.private_total, 1);
    assert_eq!(pp.reproduce_cmd, "mochi probe run visual_check");
    assert!(pp.probe_source_hash.as_deref().is_some_and(|h| h.len() == 64));
    assert_eq!(pp.artifacts.len(), 1);

    let art = &pp.artifacts[0];
    assert_eq!(art.mime_type, "image/png");
    assert_eq!(art.width, Some(2));
    assert_eq!(art.height, Some(2));
    assert_eq!(art.blake3.len(), 64);
    assert!(art.rel_path.starts_with("proof/visual_check/"));
    assert!(report.report_dir.join(&art.rel_path).is_file());

    // Markdown & HTML contents.
    let md = fs::read_to_string(&report.markdown_path)?;
    assert!(md.contains("VERIFIED PASS"));
    assert!(md.contains(&format!("]({})", art.rel_path)));
    assert!(md.contains("mochi probe run visual_check"));
    assert!(md.contains("held-out private case"));

    let html = fs::read_to_string(&report.html_path)?;
    assert!(html.contains("<!DOCTYPE html>"));
    assert!(html.contains("data:image/png;base64,"));
    assert!(html.contains("VERIFIED PASS"));
    assert!(html.contains("mochi probe run visual_check"));

    // Terminal renderer & chat card.
    let term_plain = render_walkthrough_terminal(&report, false);
    assert!(!term_plain.contains("\x1b["));
    assert!(term_plain.contains("VERIFIED PASS"));
    assert!(term_plain.contains("visual_check"));
    let term_color = render_walkthrough_terminal(&report, true);
    assert!(term_color.contains("\x1b["));
    let card = format_chat_completion_card(&report);
    assert!(card.contains("[VERIFIED PASS]"));
    assert!(card.contains("1/1 Probes PASS"));
    assert!(card.contains("/report"));

    // Loaders & listing.
    let latest = load_latest_walkthrough(conv_dir)?.expect("latest report exists");
    assert_eq!(latest.run_id, report.run_id);
    let loaded = load_walkthrough(conv_dir, &report.run_id)?;
    assert_eq!(loaded.verdict, WalkthroughVerdict::VerifiedPass);
    let listed = list_walkthroughs(conv_dir)?;
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].run_id, report.run_id);
    assert_eq!(listed[0].visual_proofs, 1);

    // Export modes: .html, .md (+ proof/), and directory bundle.
    let html_dst = export_tmp.path().join("single.html");
    export_walkthrough(&report, &html_dst)?;
    assert!(fs::read_to_string(&html_dst)?.contains("data:image/png;base64,"));

    let md_dir = export_tmp.path().join("md_out");
    fs::create_dir_all(&md_dir)?;
    let md_dst = md_dir.join("summary.md");
    export_walkthrough(&report, &md_dst)?;
    assert!(md_dst.is_file());
    assert!(md_dir.join(&art.rel_path).is_file());

    let bundle_dst = export_tmp.path().join("bundle");
    export_walkthrough(&report, &bundle_dst)?;
    assert!(bundle_dst.join("walkthrough.html").is_file());
    assert!(bundle_dst.join("walkthrough.md").is_file());
    assert!(bundle_dst.join("evidence.json").is_file());
    assert!(bundle_dst.join(&art.rel_path).is_file());

    Ok(())
}

#[tokio::test]
async fn adversarial_symlink_escape_and_invalid_images_fail_closed() -> Result<()> {
    let ws_tmp = make_temp_dir()?;
    let outside_tmp = make_temp_dir()?;
    let conv_tmp = make_temp_dir()?;
    let ws = ws_tmp.path();
    let outside = outside_tmp.path();

    // Verify outside_dir is genuinely outside BOTH workspace AND /tmp (/private/tmp).
    let canon_ws = fs::canonicalize(ws)?;
    let canon_outside = fs::canonicalize(outside)?;
    assert!(!canon_outside.starts_with(&canon_ws));
    if let Ok(canon_tmp) = fs::canonicalize("/tmp") {
        assert!(
            !canon_outside.starts_with(&canon_tmp),
            "test precondition: outside_dir must not be under /tmp"
        );
    }

    let secret_png = outside.join("secret.png");
    write_valid_png(&secret_png, 4, 4)?;

    // Symlink inside workspace pointing to outside PNG.
    let symlink_path = ws.join("escape_link.png");
    #[cfg(unix)]
    std::os::unix::fs::symlink(&secret_png, &symlink_path)?;

    // Relative `..` path escaping workspace into outside dir.
    let outside_name = outside.file_name().unwrap().to_string_lossy();
    let traversal_rel = format!("../{outside_name}/secret.png");

    // Fake .png (invalid magic bytes) inside workspace.
    fs::write(ws.join("fake.png"), b"this is not a real png file")?;

    let hostile_output = json!({
        "symlink_rel": "escape_link.png",
        "symlink_abs": symlink_path.display().to_string(),
        "traversal": traversal_rel,
        "direct_outside": secret_png.display().to_string(),
        "http_url": "https://example.com/a.png",
        "data_url": "data:image/png;base64,iVBORw0KGgo=",
        "nul_path": "escape_link.png\0extra",
        "fake_magic": "fake.png",
        "empty": ""
    });

    let extracted = extract_verified_output_images(&hostile_output, ws);
    assert!(
        extracted.is_empty(),
        "hostile symlink/traversal/invalid images must be rejected, got: {extracted:?}"
    );

    // Also verify generate_and_save_walkthrough independently re-verifies and archives 0 proofs!
    let outcome = RequestOutcome {
        request_id: "case_escape".into(),
        passed: true,
        from_cache: false,
        escalated: false,
        confidence: None,
        summary: "ok".into(),
        raw_stdout: String::new(),
        is_private: false,
        adapter_error: false,
        skipped: false,
        cache_key: None,
        media_paths: vec![
            "escape_link.png".into(),
            symlink_path.display().to_string(),
            traversal_rel,
            secret_png.display().to_string(),
            "fake.png".into(),
        ],
        observed_preview: None,
        escalation_prompt: None,
        escalation_request_id: None,
    };
    let probe_report = ProbeReport {
        probe_name: "escape_probe".into(),
        outcomes: vec![outcome],
        cleanup_ok: true,
        cleanup_error: None,
        cache_hits: 0,
        elapsed_ms: 15,
    };

    let report = generate_and_save_walkthrough(WalkthroughInput {
        conv_dir: conv_tmp.path().to_path_buf(),
        workspace: ws.to_path_buf(),
        project_id: "sec-proj".into(),
        conversation_id: "sec-conv".into(),
        goal: "Test symlink containment".into(),
        summary: "Done".into(),
        escalated: false,
        failed: false,
        probes: vec![(None, probe_report)],
        probes_dir: None,
        telemetry: RunTelemetrySnapshot::default(),
        show_private_details: false,
    })
    .await?;

    assert_eq!(
        report.visual_proof_count(),
        0,
        "symlink escape must archive 0 proof artifacts"
    );
    assert!(!report.report_dir.join("proof").exists());

    // Sanity check: genuine PNGs inside workspace AND inside /tmp ARE accepted,
    // while a symlink inside /tmp pointing to outside_dir is REJECTED.
    let legit_png = ws.join("legit.png");
    write_valid_png(&legit_png, 3, 3)?;
    let ok_extracted = extract_verified_output_images(&json!({"img": "legit.png"}), ws);
    assert_eq!(ok_extracted.len(), 1);
    assert_eq!(PathBuf::from(&ok_extracted[0]), fs::canonicalize(&legit_png)?);

    #[cfg(unix)]
    if Path::new("/tmp").is_dir() {
        let tmp_sub = tempdir_in("/tmp")?;
        let tmp_png = tmp_sub.path().join("allowed_tmp.png");
        write_valid_png(&tmp_png, 2, 2)?;
        let tmp_escape = tmp_sub.path().join("tmp_symlink_escape.png");
        std::os::unix::fs::symlink(&secret_png, &tmp_escape)?;
        let out_tmp = extract_verified_output_images(
            &json!({
                "ok": tmp_png.display().to_string(),
                "escape": tmp_escape.display().to_string()
            }),
            ws,
        );
        assert_eq!(out_tmp.len(), 1);
        assert_eq!(PathBuf::from(&out_tmp[0]), fs::canonicalize(&tmp_png)?);
    }

    Ok(())
}

#[tokio::test]
async fn honest_verdicts_private_redaction_and_html_xss_escaping() -> Result<()> {
    let ws_tmp = make_temp_dir()?;
    let conv_tmp = make_temp_dir()?;

    // 1. Zero-Probe run must NEVER claim VerifiedPass.
    let zero_report = generate_and_save_walkthrough(WalkthroughInput {
        conv_dir: conv_tmp.path().to_path_buf(),
        workspace: ws_tmp.path().to_path_buf(),
        project_id: "p".into(),
        conversation_id: "c".into(),
        goal: "No probes ran".into(),
        summary: "Edited file without running probes".into(),
        escalated: false,
        failed: false,
        probes: vec![],
        probes_dir: None,
        telemetry: RunTelemetrySnapshot::default(),
        show_private_details: false,
    })
    .await?;
    assert_eq!(zero_report.verdict, WalkthroughVerdict::Partial);
    assert_ne!(zero_report.verdict, WalkthroughVerdict::VerifiedPass);

    // 2. Partial Probe (1 public pass, 1 private fail) + hostile XSS payloads everywhere.
    let xss = r#"<script>alert("xss")</script>&'"#;
    let secret_private_err = "SECRET_PRIVATE_ASSERTION_DO_NOT_LEAK_42";
    let partial_probe = ProbeReport {
        probe_name: format!("probe_{xss}"),
        outcomes: vec![
            RequestOutcome {
                request_id: format!("pub_{xss}"),
                passed: true,
                from_cache: false,
                escalated: false,
                confidence: None,
                summary: format!("passed with {xss}"),
                raw_stdout: String::new(),
                is_private: false,
                adapter_error: false,
                skipped: false,
                cache_key: None,
                media_paths: vec![],
                observed_preview: Some(format!("obs {xss}")),
                escalation_prompt: None,
                escalation_request_id: None,
            },
            RequestOutcome {
                request_id: "secret_edge_case_id".into(),
                passed: false,
                from_cache: false,
                escalated: false,
                confidence: None,
                summary: secret_private_err.into(),
                raw_stdout: String::new(),
                is_private: true,
                adapter_error: false,
                skipped: false,
                cache_key: None,
                media_paths: vec![],
                observed_preview: Some("SECRET_PRIVATE_OBSERVED_99".into()),
                escalation_prompt: None,
                escalation_request_id: None,
            },
        ],
        cleanup_ok: true,
        cleanup_error: None,
        cache_hits: 0,
        elapsed_ms: 42,
    };

    let partial_report = generate_and_save_walkthrough(WalkthroughInput {
        conv_dir: conv_tmp.path().to_path_buf(),
        workspace: ws_tmp.path().to_path_buf(),
        project_id: "p".into(),
        conversation_id: "c".into(),
        goal: format!("Goal with {xss}"),
        summary: format!("Summary with {xss}"),
        escalated: false,
        failed: false,
        probes: vec![(None, partial_probe)],
        probes_dir: None,
        telemetry: RunTelemetrySnapshot::default(),
        show_private_details: false,
    })
    .await?;

    assert_eq!(partial_report.verdict, WalkthroughVerdict::Partial);
    assert_eq!(partial_report.probes[0].public_passed, 1);
    assert_eq!(partial_report.probes[0].public_total, 1);
    assert_eq!(partial_report.probes[0].private_passed, 0);
    assert_eq!(partial_report.probes[0].private_total, 1);

    let html = fs::read_to_string(&partial_report.html_path)?;
    let md = fs::read_to_string(&partial_report.markdown_path)?;
    let ev = fs::read_to_string(&partial_report.evidence_path)?;

    // Strict XSS escaping check.
    assert!(!html.contains("<script>alert"), "raw <script> leaked into HTML");
    assert!(
        html.contains("&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;&amp;&#x27;"),
        "expected full HTML entity escaping of XSS payload"
    );

    // Private redaction check across all persisted views.
    for (name, content) in [("html", &html), ("md", &md), ("evidence", &ev)] {
        assert!(
            !content.contains(secret_private_err),
            "private failure detail leaked into {name}"
        );
        assert!(
            !content.contains("SECRET_PRIVATE_OBSERVED_99"),
            "private observed_preview leaked into {name}"
        );
        assert!(
            !content.contains("secret_edge_case_id"),
            "private case id leaked into {name}"
        );
    }
    assert!(md.contains("held-out private case"));
    assert!(html.contains("held-out private case"));

    // 3. Failing Probe (0 cases pass) -> Failed; Escalated -> Escalated.
    let failing_probe = ProbeReport {
        probe_name: "fail_only".into(),
        outcomes: vec![RequestOutcome {
            request_id: "c1".into(),
            passed: false,
            from_cache: false,
            escalated: false,
            confidence: None,
            summary: "assertion failed".into(),
            raw_stdout: String::new(),
            is_private: false,
            adapter_error: false,
            skipped: false,
            cache_key: None,
            media_paths: vec![],
            observed_preview: None,
            escalation_prompt: None,
            escalation_request_id: None,
        }],
        cleanup_ok: true,
        cleanup_error: None,
        cache_hits: 0,
        elapsed_ms: 10,
    };
    let failed_report = generate_and_save_walkthrough(WalkthroughInput {
        conv_dir: conv_tmp.path().to_path_buf(),
        workspace: ws_tmp.path().to_path_buf(),
        project_id: "p".into(),
        conversation_id: "c".into(),
        goal: "Fail run".into(),
        summary: "Failed".into(),
        escalated: false,
        failed: false,
        probes: vec![(None, failing_probe.clone())],
        probes_dir: None,
        telemetry: RunTelemetrySnapshot::default(),
        show_private_details: false,
    })
    .await?;
    assert_eq!(failed_report.verdict, WalkthroughVerdict::Failed);

    let esc_report = generate_and_save_walkthrough(WalkthroughInput {
        conv_dir: conv_tmp.path().to_path_buf(),
        workspace: ws_tmp.path().to_path_buf(),
        project_id: "p".into(),
        conversation_id: "c".into(),
        goal: "Escalated run".into(),
        summary: "Waiting on human".into(),
        escalated: true,
        failed: false,
        probes: vec![(None, failing_probe)],
        probes_dir: None,
        telemetry: RunTelemetrySnapshot::default(),
        show_private_details: false,
    })
    .await?;
    assert_eq!(esc_report.verdict, WalkthroughVerdict::Escalated);

    // Listing returns newest-first across all 4 reports.
    let all = list_walkthroughs(conv_tmp.path())?;
    assert_eq!(all.len(), 4);
    assert_eq!(all[0].run_id, esc_report.run_id);

    Ok(())
}

#[tokio::test]
async fn verify_walkthrough_live_detects_pass_workspace_breakage_and_source_tampering() -> Result<()>
{
    let ws_tmp = make_temp_dir()?;
    let conv_tmp = make_temp_dir()?;
    let ws = ws_tmp.path();
    let conv_dir = conv_tmp.path();
    let probes_dir = conv_dir.join("probes");
    let cache_dir = conv_dir.join("spec_cache");
    let bin_dir = cache_dir.join("probe_bins");

    fs::write(ws.join("app.txt"), "state=v2\n")?;
    let probe_dir = write_visual_probe(&probes_dir, "live_verify_probe")?;
    let spec = load_rust_probe_caged(&probe_dir, &bin_dir, None, false)?;

    let runner = ProbeRunner::new(SpecCache::open(&cache_dir)?, ws)
        .with_probes_dir(&probes_dir)
        .with_sandbox_enabled(false)
        .with_redact_private(false);
    let probe_report = runner.run(&spec, None).await?;
    assert!(probe_report.all_passed());

    let walkthrough = generate_and_save_walkthrough(WalkthroughInput {
        conv_dir: conv_dir.to_path_buf(),
        workspace: ws.to_path_buf(),
        project_id: "live-proj".into(),
        conversation_id: "live-conv".into(),
        goal: "Live verification".into(),
        summary: "Passing baseline".into(),
        escalated: false,
        failed: false,
        probes: vec![(None, probe_report)],
        probes_dir: Some(probes_dir.clone()),
        telemetry: RunTelemetrySnapshot::default(),
        show_private_details: false,
    })
    .await?;
    assert_eq!(walkthrough.verdict, WalkthroughVerdict::VerifiedPass);

    // 1. Live verify against passing workspace -> matches_report && all_passed_now.
    let live_ok = verify_walkthrough_live(&walkthrough, &probes_dir, &cache_dir, false).await?;
    assert!(live_ok.matches_report, "expected match: {live_ok:?}");
    assert!(live_ok.all_passed_now, "expected pass: {live_ok:?}");
    assert_eq!(live_ok.probes.len(), 1);
    assert!(live_ok.probes[0].source_hash_matched);
    assert!(!live_ok.probes[0].missing);

    // 2. Mutate workspace to break the Probe -> matches_report == false && all_passed_now == false.
    fs::write(ws.join("app.txt"), "state=broken\n")?;
    let live_broken =
        verify_walkthrough_live(&walkthrough, &probes_dir, &cache_dir, false).await?;
    assert!(!live_broken.matches_report);
    assert!(!live_broken.all_passed_now);
    assert!(live_broken.probes[0].recorded_passed);
    assert!(!live_broken.probes[0].live_passed);
    assert!(live_broken.probes[0].source_hash_matched);

    // 3. Restore workspace, but tamper with probe.rs -> source_hash_matched == false -> matches_report == false.
    fs::write(ws.join("app.txt"), "state=v2\n")?;
    let rs_path = probe_dir.join("probe.rs");
    let mut rs_src = fs::read_to_string(&rs_path)?;
    rs_src.push_str("\n// tampered\n");
    fs::write(&rs_path, rs_src)?;
    let live_tampered =
        verify_walkthrough_live(&walkthrough, &probes_dir, &cache_dir, false).await?;
    assert!(live_tampered.all_passed_now);
    assert!(!live_tampered.probes[0].source_hash_matched);
    assert!(!live_tampered.matches_report);

    Ok(())
}

#[test]
fn load_walkthrough_rejects_path_traversal_and_invalid_run_ids() -> Result<()> {
    let conv_tmp = make_temp_dir()?;
    let conv_dir = conv_tmp.path();
    fs::create_dir_all(conv_dir.join("reports"))?;

    for bad_id in [
        "../etc",
        "..",
        ".",
        "",
        "a/b",
        r"a\b",
        "run..1",
        "run.json",
        "bad\0id",
        "has space",
    ] {
        let err = load_walkthrough(conv_dir, bad_id)
            .expect_err(&format!("expected Err for invalid run_id '{bad_id}'"));
        assert!(
            err.to_string().contains("invalid report run_id"),
            "unexpected error for '{bad_id}': {err}"
        );
    }

    assert!(load_latest_walkthrough(conv_dir)?.is_none());
    Ok(())
}

struct StubEvaluator {
    media_paths: Vec<String>,
}

#[async_trait::async_trait]
impl SubjectiveEvaluator for StubEvaluator {
    async fn evaluate(
        &self,
        _rubric: &str,
        _context: &str,
        _adapter_output: &serde_json::Value,
        _high_stake: bool,
    ) -> Result<JudgeOutcome> {
        Ok(JudgeOutcome {
            passed: true,
            escalated: false,
            confidence: Some(0.95),
            summary: "visual check looks good".into(),
            media_paths: self.media_paths.clone(),
        })
    }
}

#[tokio::test]
async fn subjective_probe_preserves_evaluator_media_and_merges_verified_output_images() -> Result<()>
{
    let ws_tmp = make_temp_dir()?;
    let conv_tmp = make_temp_dir()?;
    let ws = ws_tmp.path();
    let probes_dir = conv_tmp.path().join("probes");
    let cache_dir = conv_tmp.path().join("spec_cache");
    let bin_dir = cache_dir.join("probe_bins");

    let eval_png = ws.join("eval_shot.png");
    let adapter_png = ws.join("adapter_shot.png");
    write_valid_png(&eval_png, 2, 2)?;
    write_valid_png(&adapter_png, 2, 2)?;

    let dir = probes_dir.join("subj_probe");
    fs::create_dir_all(dir.join("public"))?;
    fs::write(
        dir.join("probe.rs"),
        r####"fn main() {
    if std::env::args().nth(1).as_deref() == Some("--describe") {
        println!("{}", r##"{"name":"subj_probe","spec_code":"subjective"}"##);
    }
}
"####,
    )?;
    fs::write(
        dir.join("public/01_ui.json"),
        r#"{"action":"ui","payload":{},"check":{"kind":"subjective","rubric":"looks crisp"},"timeout_sec":10}"#,
    )?;
    fs::write(
        dir.join("adapter"),
        r#"#!/usr/bin/env python3
import json, sys
for line in sys.stdin:
    req = json.loads(line)
    if req.get("op") == "finalize":
        print(json.dumps({"id": req["id"], "ok": True, "output": {}}), flush=True)
        break
    print(json.dumps({"id": req["id"], "ok": True, "output": {"a": "eval_shot.png", "b": "adapter_shot.png"}}), flush=True)
"#,
    )?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(dir.join("adapter"), fs::Permissions::from_mode(0o755))?;
    }

    let spec = load_rust_probe_caged(&dir, &bin_dir, None, false)?;
    let eval = StubEvaluator {
        media_paths: vec![fs::canonicalize(&eval_png)?.display().to_string()],
    };
    let runner = ProbeRunner::new(SpecCache::open(&cache_dir)?, ws)
        .with_probes_dir(&probes_dir)
        .with_sandbox_enabled(false)
        .with_redact_private(false);
    let report = runner.run(&spec, Some(&eval)).await?;
    assert!(report.all_passed(), "{}", report.format_summary());
    assert_eq!(
        report.outcomes[0].media_paths.len(),
        2,
        "expected evaluator media preserved + adapter image merged without duplicate: {:?}",
        report.outcomes[0].media_paths
    );
    assert_eq!(
        PathBuf::from(&report.outcomes[0].media_paths[0]),
        fs::canonicalize(&eval_png)?
    );
    assert_eq!(
        PathBuf::from(&report.outcomes[0].media_paths[1]),
        fs::canonicalize(&adapter_png)?
    );

    Ok(())
}

#[tokio::test]
async fn tui_report_modal_and_offline_subjective_verify_skip_notice() -> Result<()> {
    use mochi::config::{MochiConfig, UserSettings};
    use mochi::tui_state::{AppState, UiCommand, UiUpdate};
    use opentui::input::{KeyCode, Modifiers};

    let ws_tmp = make_temp_dir()?;
    let conv_tmp = make_temp_dir()?;
    let ws = ws_tmp.path();
    let conv_dir = conv_tmp.path();
    let probes_dir = conv_dir.join("probes");
    let cache_dir = conv_dir.join("spec_cache");
    let bin_dir = cache_dir.join("probe_bins");

    let shot = ws.join("ui.png");
    write_valid_png(&shot, 3, 3)?;

    let dir = probes_dir.join("subj_skip_probe");
    fs::create_dir_all(dir.join("public"))?;
    fs::write(
        dir.join("probe.rs"),
        r####"fn main() {
    if std::env::args().nth(1).as_deref() == Some("--describe") {
        println!("{}", r##"{"name":"subj_skip_probe","spec_code":"subjective"}"##);
    }
}
"####,
    )?;
    fs::write(
        dir.join("public/01_ui.json"),
        r#"{"action":"ui","payload":{},"check":{"kind":"subjective","rubric":"clean"},"timeout_sec":10}"#,
    )?;
    fs::write(
        dir.join("adapter"),
        "#!/usr/bin/env python3\nimport json, sys\nfor line in sys.stdin:\n    req = json.loads(line)\n    if req.get('op') == 'finalize':\n        print(json.dumps({'id': req['id'], 'ok': True, 'output': {}}), flush=True)\n        break\n    print(json.dumps({'id': req['id'], 'ok': True, 'output': {'img': 'ui.png'}}), flush=True)\n",
    )?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(dir.join("adapter"), fs::Permissions::from_mode(0o755))?;
    }

    let spec = load_rust_probe_caged(&dir, &bin_dir, None, false)?;
    let eval = StubEvaluator { media_paths: vec![] };
    let runner = ProbeRunner::new(SpecCache::open(&cache_dir)?, ws)
        .with_probes_dir(&probes_dir)
        .with_sandbox_enabled(false)
        .with_redact_private(false);
    let rep_probe = runner.run(&spec, Some(&eval)).await?;
    let report = generate_and_save_walkthrough(WalkthroughInput {
        conv_dir: conv_dir.to_path_buf(),
        workspace: ws.to_path_buf(),
        project_id: "p".into(),
        conversation_id: "c".into(),
        goal: "Polish UI".into(),
        summary: "Updated card spacing".into(),
        escalated: false,
        failed: false,
        probes: vec![(None, rep_probe)],
        probes_dir: Some(probes_dir.clone()),
        telemetry: RunTelemetrySnapshot::default(),
        show_private_details: false,
    })
    .await?;

    // Offline live verify must transparently surface skipped subjective count in detail.
    let live = verify_walkthrough_live(&report, &probes_dir, &cache_dir, false).await?;
    assert_eq!(live.probes.len(), 1);
    assert_eq!(live.probes[0].skipped_subjective, 1);
    assert!(live.probes[0].detail.contains("skipped"));

    // TUI ReportReady pushes completion card into chat_history, and /report modal handles keys cleanly.
    let cfg = MochiConfig::for_workspace(ws);
    let mut app = AppState::from_config_with_data_dir(
        &cfg,
        &UserSettings::default(),
        conv_dir.join("config.toml"),
        conv_dir.to_path_buf(),
    );
    app.wizard.active = false;
    app.apply_update(UiUpdate::ReportReady(Box::new(report.clone())));
    assert!(app.chat_history.iter().any(|e| e.line.contains("VERIFIED PASS") && e.line.contains("/report")));

    app.input = "/report".into();
    assert!(matches!(app.submit_chat_input(), Some(UiCommand::LoadLatestReport)));
    assert!(app.report_modal.open);
    assert!(matches!(app.handle_key(KeyCode::Char('o'), Modifiers::NONE), Some(UiCommand::OpenPath(p)) if p == report.html_path));
    assert!(matches!(app.handle_key(KeyCode::Char('v'), Modifiers::NONE), Some(UiCommand::VerifyLatestReport)));
    assert!(app.report_modal.verifying);
    app.apply_update(UiUpdate::ReportVerified(Ok(live)));
    assert!(!app.report_modal.verifying && app.report_modal.live_verify.is_some());
    assert!(matches!(app.handle_key(KeyCode::Char('e'), Modifiers::NONE), Some(UiCommand::ExportLatestReport)));
    assert!(app.handle_key(KeyCode::Escape, Modifiers::NONE).is_none());
    assert!(!app.report_modal.open);
    Ok(())
}
