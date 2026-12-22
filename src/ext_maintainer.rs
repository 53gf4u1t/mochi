use crate::{
    agent_bridge::{AgentBridge, BridgeRole},
    agent_runtime::{
        CommonToolOutcome, FreehandDriver, PlanGate, RejectedCallBreaker, StepChecklist,
        close_skipped_calls, collect_bash_batch, dispatch_common_tool, drain_web_notifications,
        flush_breaker_redirect, push_web_notification, record_bash_batch_results, run_llm_turn,
    },
    config::{MochiConfig, load_persona}, envelope::{Sender, parse_envelope}, ext_router::AgentRole,
    ext_runtime::AgentExtensions, ext_store::{ensure_extensions_repo, git_commit_if_dirty, git_history},
    llm::{LlmClient, MessageRole, ResourceMeter, ResponseItem, ToolChoice, TranscriptRecord, now_unix_ms},
    prompts::{extract_json_value, system_enhancer_system_prompt}, sandbox::SandboxPolicy,
    system_log::{self, SystemEventKind}, tools::system_enhancer_tools, transcript::Transcript,
    web_research::{WebResearchManager, WebToolkit, is_web_research_tool, sleep_until_next_result},
};
use anyhow::{Context, Result};
use std::{fs, io::{BufRead, BufReader, Read}, path::{Path, PathBuf}, process::Command, sync::Arc};

const MAX_INSPECT_BYTES: u64 = 8 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct PostTaskEvolutionTrigger {
    pub probes_passed: bool, pub summary: String, pub hardener_sessions: usize, pub web_research_used: bool,
    pub user_feedback_turns: usize, pub used_extensions: Vec<String>, pub ephemeral_dir: PathBuf, pub conversation_dir: PathBuf,
}
impl PostTaskEvolutionTrigger {
    pub fn from_conversation(cfg: &MochiConfig, probes_passed: bool, summary: String) -> Self {
        let (spec_path, subconvs) = (cfg.specifier_transcript_path(), cfg.conversation_dir.join("subconversations"));
        let spec_full = Transcript::full_log_path_for(&spec_path);
        let spec_src = if spec_full.is_file() { &spec_full } else { &spec_path };
        Self {
            probes_passed, summary, hardener_sessions: count_hardener_sessions(&subconvs.join("hardeners")),
            web_research_used: dir_has_any_files(&cfg.research_dir()),
            user_feedback_turns: count_user_turns_bounded(spec_src).saturating_sub(1),
            used_extensions: detect_used_persistent_skills(&cfg.resolved_data_dir(), &subconvs),
            ephemeral_dir: cfg.ephemeral_extensions_dir(), conversation_dir: cfg.conversation_dir.clone(),
        }
    }
}

fn for_each_transcript_record(path: &Path, mut f: impl FnMut(TranscriptRecord)) {
    let Ok(file) = fs::File::open(path) else { return };
    for line in BufReader::new(file.take(MAX_INSPECT_BYTES)).lines().map_while(Result::ok) {
        if let Ok(rec) = serde_json::from_str::<TranscriptRecord>(line.trim()) { f(rec); }
    }
}
fn count_user_turns_bounded(path: &Path) -> usize {
    let mut count = 0usize;
    for_each_transcript_record(path, |rec| {
        if let ResponseItem::Message { role: MessageRole::User, content } = &rec.item {
            let is_user = match parse_envelope(content) {
                Some(env) => env.from.eq_ignore_ascii_case("user"),
                None => rec.meta.as_ref().and_then(|m| m.from.as_deref()).is_none_or(|f| f == "user"),
            };
            if is_user { count += 1; }
        }
    });
    count
}
fn count_hardener_sessions(hardeners_dir: &Path) -> usize {
    fs::read_dir(hardeners_dir).ok().into_iter().flatten().flatten().filter(|e| {
        let p = e.path(); p.is_file() && p.file_name().and_then(|s| s.to_str()).is_some_and(|n| n.ends_with(".jsonl") && !n.ends_with("_full.jsonl"))
    }).count()
}
fn has_token_boundary(haystack: &str, needle: &str) -> bool {
    let is_word = |b: u8| matches!(b, b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'-' | b'_');
    let (bytes, mut start) = (haystack.as_bytes(), 0usize);
    while let Some(rel) = haystack[start..].find(needle) {
        let (idx, end) = (start + rel, start + rel + needle.len());
        if (idx == 0 || !is_word(bytes[idx - 1])) && (end == bytes.len() || !is_word(bytes[end])) { return true; }
        start = idx + needle.len().max(1);
    }
    false
}
fn detect_used_persistent_skills(data_dir: &Path, subconvs_dir: &Path) -> Vec<String> {
    let Ok(rd) = fs::read_dir(data_dir.join("extensions").join("skills")) else { return Vec::new() };
    let skill_names: Vec<String> = rd.flatten().filter(|e| e.path().is_dir()).filter_map(|e| e.file_name().to_str().map(String::from)).filter(|n| !n.starts_with('.')).collect();
    if skill_names.is_empty() || !subconvs_dir.is_dir() { return Vec::new(); }
    let (mut found, mut stack) = (std::collections::BTreeSet::new(), vec![subconvs_dir.to_path_buf()]);
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else { continue };
        for ent in entries.flatten() {
            let p = ent.path();
            if p.is_dir() { stack.push(p); continue; }
            if p.extension().and_then(|s| s.to_str()) != Some("jsonl") { continue; }
            for_each_transcript_record(&p, |rec| {
                let ResponseItem::FunctionCall { name: tool, arguments, .. } = rec.item else { return };
                let Ok(args) = serde_json::from_str::<serde_json::Value>(&arguments) else { return };
                if tool == "bash" && let Some(cmd) = args.get("command").and_then(|v| v.as_str()) {
                    for sn in &skill_names {
                        if !found.contains(sn) && (has_token_boundary(cmd, &format!("skills/{sn}")) || has_token_boundary(cmd, &format!("mochi skill read {sn}"))) { found.insert(sn.clone()); }
                    }
                }
            });
        }
    }
    found.into_iter().collect()
}
fn dir_has_any_files(dir: &Path) -> bool { walkdir::WalkDir::new(dir).follow_links(false).into_iter().flatten().any(|e| e.file_type().is_file()) }
fn git_stdout(ext_dir: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new("git").args(args).current_dir(ext_dir).env("GIT_CONFIG_GLOBAL", "/dev/null").env("GIT_CONFIG_NOSYSTEM", "1").output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string()).filter(|s| !s.is_empty())
}

pub fn should_run_post_task_evolution(cfg: &MochiConfig, trigger: &PostTaskEvolutionTrigger) -> bool {
    if !cfg.extensions_settings.auto_evolve { return false; }
    if trigger.probes_passed {
        dir_has_any_files(&trigger.ephemeral_dir) || trigger.hardener_sessions > 0 || trigger.web_research_used || trigger.user_feedback_turns > 0
    } else {
        !trigger.used_extensions.is_empty()
            && git_history(&cfg.resolved_data_dir(), 4).iter().any(|c| !c.subject.starts_with("chore(ext): initialize") && !c.subject.starts_with("chore(init):"))
    }
}

async fn run_enhancer_loop(cfg: &MochiConfig, llm: Arc<dyn LlmClient>, prompt: &str, from: Sender, allow_web_and_net: bool, mut extra_ro_paths: Vec<PathBuf>) -> Result<String> {
    let data_dir = cfg.resolved_data_dir();
    let (ext_dir, eph_dir) = (ensure_extensions_repo(&data_dir).context("initialize Mochi extensions git repo")?, cfg.ephemeral_extensions_dir());
    let _ = fs::create_dir_all(&eph_dir);
    let (web_enabled, log_path) = (allow_web_and_net && cfg.web_research_enabled, data_dir.join("extensions_enhancer.jsonl"));
    let full_log_str = Transcript::full_log_path_for(&log_path).to_string_lossy().into_owned();
    let ext_rt = AgentExtensions::load_for_config(cfg, AgentRole::Specifier);
    let bridge = AgentBridge::start(cfg, BridgeRole::SystemEnhancer, Some(ext_rt.clone()), None).await.ok();
    let sys = ext_rt.augment_for_bash(system_enhancer_system_prompt(
        &load_persona(&cfg.persona_path), &cfg.workspace_dir.display().to_string(),
        &ext_dir.display().to_string(), &eph_dir.display().to_string(), web_enabled, Some(&full_log_str),
    )).await;
    let mut transcript = Transcript::load_or_new(sys.clone(), Some(log_path))?;
    if let Some(fl) = transcript.full_log_path() { extra_ro_paths.push(fl.to_path_buf()); }
    let run_cwd = if allow_web_and_net { ext_dir.clone() } else { cfg.workspace_dir.clone() };
    let mut base_cfg = cfg.clone();
    base_cfg.workspace_dir = run_cwd.clone();
    let mut policy = SandboxPolicy::from_config(&base_cfg).with_workspace_readonly(!allow_web_and_net).with_protected_probe_dir(cfg.probes_dir())
        .with_protected_repo_root(cfg.workspace_dir.clone()).with_extensions_from_config(cfg, true).with_extra_readonly_paths(extra_ro_paths);
    if web_enabled { policy.set_allow_network(true); }
    if let Some(b) = &bridge { policy = policy.with_bridge(b.addr_string(), b.port(), b.token().to_string()); }
    let (model, ctx_limit, max_steps) = (cfg.specifier_model.clone(), cfg.effective_context_budget(None), crate::config::effective_step_limit(cfg.max_executor_turns));
    let mut meter = ResourceMeter::new(cfg.max_executor_turns, ctx_limit).with_compaction_ratio(0.75);
    let mut drv = FreehandDriver::new(&run_cwd, cfg.max_timeout_sec.min(180), ctx_limit, 0.75, policy, None, None);
    drv.resolve_dynamic_context(cfg, llm.as_ref(), &model, false, &mut meter).await;
    let mut web = web_enabled.then(|| {
        let tk = WebToolkit::new(data_dir.clone(), cfg.web_search_port, cfg.web_search_url.clone());
        WebResearchManager::new(Arc::clone(&llm), cfg.research_model.clone(), tk, Some(cfg.research_dir()))
            .with_config(cfg.clone()).with_session_prefix(cfg.project_session_id("web_research", "system_enhancer")).with_max_steps(cfg.max_specifier_turns)
    });
    let (tools, sid, spill_dir) = (system_enhancer_tools(web_enabled), cfg.project_session_id("system_enhancer", "main"), cfg.tool_outputs_dir());
    transcript.sync_meter(&mut meter);
    transcript.push_sender_message(from, None, prompt, Some(&meter.format()), now_unix_ms())?;
    let (mut final_summary, mut plan_gate, checklist, mut breaker, mut parse_errs) = (
        String::new(), PlanGate::new("system_enhancer", &cfg.conv_scratchpad_dir(), "enhancer"), StepChecklist::new(), RejectedCallBreaker::default(), 0usize,
    );
    for step in 1..=max_steps {
        if let Some(w) = &mut web { drain_web_notifications(w, &mut transcript, Some(&spill_dir))?; }
        let turn = run_llm_turn(&drv, &mut transcript, &mut meter, llm.as_ref(), &model, &sys, &tools, ToolChoice::Auto, &sid, "system_enhancer", step, None).await?;
        let (resp, mut calls) = (turn.resp, turn.calls);
        calls.sort_by_key(|(_, n, _)| match n.as_str() { "mark_prunable" => 0u8, "plan" | "update_steps" => 1u8, "done" => 3u8, _ => 2u8 });
        if calls.is_empty() {
            if let Some(w) = &mut web && w.active_count() > 0 && let Some(n) = sleep_until_next_result(w).await {
                push_web_notification(&mut transcript, &n, Some(&spill_dir))?; continue;
            }
            let txt = resp.output_text().trim().to_string();
            if !txt.is_empty() && plan_gate.is_submitted() { final_summary = txt; break; }
            parse_errs += 1;
            if parse_errs > 5 { if let Some(w) = &mut web { w.kill_all(); } anyhow::bail!("SystemEnhancer exceeded empty/no-tool-call retry limit"); }
            let notice = if !plan_gate.is_submitted() { "Call `plan` first, then execute with tools and call `done`." } else { "Call tools to complete the task and finish with `done`." };
            transcript.sync_meter(&mut meter); transcript.push_system_notice(notice, Some(&meter.format()))?; continue;
        }
        parse_errs = 0;
        let only_async = calls.iter().all(|(_, n, _)| is_web_research_tool(n));
        let (mut async_dispatched, mut done_hit, mut pending_redirect, mut idx) = (false, false, None::<String>, 0usize);
        while idx < calls.len() {
            if calls[idx].1 == "bash" {
                let col = match collect_bash_batch(&calls, &mut idx, Some(&plan_gate), &mut breaker, &mut pending_redirect, &mut transcript, &mut meter) {
                    Ok(c) => c, Err(e) => { let _ = close_skipped_calls(&calls[idx..], &format!("aborted: {e}"), &mut transcript); return Err(e); }
                };
                if let Some(msg) = col.aborted { close_skipped_calls(&calls[idx..], &msg, &mut transcript)?; anyhow::bail!("SystemEnhancer {msg}"); }
                if !col.batch.is_empty() {
                    let res = drv.exec_bash_batch("system_enhancer", cfg, &col.batch).await;
                    match record_bash_batch_results(col.batch, col.raw_args, res, &mut breaker, &mut pending_redirect, &mut transcript, &mut meter, |_, _, o| o) {
                        Ok(Some(msg)) => { close_skipped_calls(&calls[idx..], &msg, &mut transcript)?; anyhow::bail!("SystemEnhancer {msg}"); }
                        Ok(None) => {}
                        Err(e) => { let _ = close_skipped_calls(&calls[idx..], &format!("aborted: {e}"), &mut transcript); return Err(e); }
                    }
                }
                continue;
            }
            let (cid, name, raw_args) = &calls[idx];
            idx += 1;
            match dispatch_common_tool(cid, name, raw_args, Some(&mut plan_gate), Some(&checklist), &mut breaker, &mut pending_redirect, web.as_mut(), None, &mut transcript, &mut meter) {
                Ok(CommonToolOutcome::Aborted(msg)) => { close_skipped_calls(&calls[idx..], &msg, &mut transcript)?; anyhow::bail!("SystemEnhancer {msg}"); }
                Ok(CommonToolOutcome::Handled { async_dispatched: d }) => { async_dispatched |= d; continue; }
                Ok(CommonToolOutcome::NotHandled) => {}
                Err(e) => { let _ = close_skipped_calls(&calls[idx..], &format!("aborted: {e}"), &mut transcript); return Err(e); }
            }
            if name == "done" {
                let summary = extract_json_value(raw_args).ok().and_then(|v| v.get("summary").and_then(|s| s.as_str()).map(|s| s.trim().to_string())).unwrap_or_default();
                breaker.record_progress();
                final_summary = if summary.is_empty() { "ok".into() } else { summary };
                system_log::emit(cfg.project_id.as_deref(), cfg.conversation_id.as_deref(), SystemEventKind::ExtensionEvent {
                    action: "enhancer_done".into(), kind: "extensions".into(), name: ext_dir.display().to_string(), ok: true, detail: final_summary.chars().take(180).collect(),
                });
                transcript.push(ResponseItem::function_call_output(cid.clone(), "ok"))?;
                close_skipped_calls(&calls[idx..], "extension task completed via done", &mut transcript)?;
                done_hit = true; break;
            } else {
                transcript.sync_meter(&mut meter);
                transcript.push(ResponseItem::function_call_output(cid.clone(), format!("Unknown tool `{name}`.")))?;
                if let Some(msg) = breaker.track_rejection(name, raw_args, &mut pending_redirect) {
                    close_skipped_calls(&calls[idx..], &msg, &mut transcript)?; anyhow::bail!("SystemEnhancer {msg}");
                }
            }
        }
        if done_hit { break; }
        flush_breaker_redirect(pending_redirect, &mut transcript, &mut meter)?;
        if only_async && async_dispatched && let Some(w) = &mut web && w.active_count() > 0 && let Some(n) = sleep_until_next_result(w).await {
            push_web_notification(&mut transcript, &n, Some(&spill_dir))?;
        }
    }
    if let Some(w) = &mut web { w.kill_all(); }
    Ok(if final_summary.is_empty() { "SystemEnhancer finished without calling done.".into() } else { final_summary })
}

fn format_recent_git(data_dir: &Path, limit: usize) -> String {
    let lines: Vec<String> = git_history(data_dir, limit).into_iter().map(|c| format!("- {} {} ({})", c.sha, c.subject, c.date)).collect();
    if lines.is_empty() { "(none yet)".into() } else { lines.join("\n") }
}
fn conv_review_paths(cfg: &MochiConfig, conv_dir: &Path) -> (PathBuf, PathBuf, Vec<PathBuf>, String) {
    let (subconvs, probes_dir, spec_log) = (conv_dir.join("subconversations"), conv_dir.join("probes"), cfg.specifier_transcript_path());
    let spec_full = Transcript::full_log_path_for(&spec_log);
    let ro_paths: Vec<PathBuf> = [&subconvs, &probes_dir, &spec_full, &spec_log].into_iter().filter(|p| p.exists()).cloned().collect();
    let spec_display = if spec_full.is_file() { spec_full.display().to_string() } else if spec_log.is_file() { spec_log.display().to_string() } else { "(none)".into() };
    (subconvs, probes_dir, ro_paths, spec_display)
}

pub async fn run_extension_request(cfg: &MochiConfig, llm: Arc<dyn LlmClient>, request: &str) -> Result<String> {
    let data_dir = cfg.resolved_data_dir();
    let ext_dir = ensure_extensions_repo(&data_dir)?;
    let prompt = format!("Extension request:\n{request}\n\nExtensions repo: `{}`\nRecent git history:\n{}", ext_dir.display(), format_recent_git(&data_dir, 6));
    let summary = run_enhancer_loop(cfg, llm, &prompt, Sender::Specifier, true, Vec::new()).await?;
    let _ = git_commit_if_dirty(&ext_dir, "adapt(extensions): apply requested extension update");
    Ok(summary)
}

pub async fn run_post_task_evolution(cfg: &MochiConfig, llm: Arc<dyn LlmClient>, trigger: PostTaskEvolutionTrigger) -> Result<Option<String>> {
    if !should_run_post_task_evolution(cfg, &trigger) { return Ok(None); }
    let (data_dir, ext_dir) = (cfg.resolved_data_dir(), ensure_extensions_repo(&cfg.resolved_data_dir())?);
    let (head_before, (subconvs, probes_dir, ro_paths, spec_display)) = (git_stdout(&ext_dir, &["rev-parse", "--short", "HEAD"]), conv_review_paths(cfg, &trigger.conversation_dir));
    let mode_directive = if trigger.probes_passed {
        "Task outcome: PROBES PASSED. Inspect ephemeral extensions, transcripts, and Probes. Promote or refine reusable skills in `$MOCHI_EXTENSIONS_DIR` with Conventional Commits only if evidence-backed. Otherwise call `done(\"no-op\")`."
    } else {
        "Task outcome: PROBES FAILED. Do NOT promote new skills. Only revert a recent commit in `$MOCHI_EXTENSIONS_DIR` if transcripts prove it caused the failure; otherwise call `done(\"no-op\")`."
    };
    let used_str = if trigger.used_extensions.is_empty() { "(none)".into() } else { trigger.used_extensions.join(", ") };
    let prompt = format!(
        "Post-task self-improvement review:\n{mode_directive}\n- Summary: {}\n- Hardener sessions: {} | Web research: {} | User feedback turns: {}\n- Used extensions: {used_str}\n- Ephemeral extensions dir: `{}`\n- Read-only transcripts dir: `{}`\n- Read-only specifier log: `{spec_display}`\n- Read-only probes dir: `{}`\n- Recent extensions git log:\n{}",
        trigger.summary, trigger.hardener_sessions, trigger.web_research_used, trigger.user_feedback_turns,
        trigger.ephemeral_dir.display(), subconvs.display(), probes_dir.display(), format_recent_git(&data_dir, 10),
    );
    let summary = run_enhancer_loop(cfg, llm, &prompt, Sender::System, false, ro_paths).await?;
    if trigger.probes_passed { let _ = git_commit_if_dirty(&ext_dir, "feat(extensions): promote verified post-task learning"); }
    let head_after = git_stdout(&ext_dir, &["rev-parse", "--short", "HEAD"]);
    if head_after != head_before {
        let subj = git_stdout(&ext_dir, &["log", "-1", "--format=%s"]).unwrap_or(summary);
        Ok(Some(format!("Extensions updated ({}): {subj}", head_after.unwrap_or_default())))
    } else { Ok(None) }
}

/// User-invoked `/learn` (`mochi learn [focus]`) entrypoint.
pub async fn run_learn_from_conversation(cfg: &MochiConfig, llm: Arc<dyn LlmClient>, focus: Option<&str>) -> Result<String> {
    let (data_dir, ext_dir) = (cfg.resolved_data_dir(), ensure_extensions_repo(&cfg.resolved_data_dir())?);
    let (head_before, (subconvs, probes_dir, ro_paths, spec_display)) = (git_stdout(&ext_dir, &["rev-parse", "--short", "HEAD"]), conv_review_paths(cfg, &cfg.conversation_dir));
    let focus_line = focus.map(str::trim).filter(|s| !s.is_empty()).map(|s| format!("- Focus: {s}\n")).unwrap_or_default();
    let prompt = format!(
        "User invoked `/learn` for extensions repo `{}`.\n{focus_line}Inspect the read-only conversation logs for repeatable user corrections, environment gotchas, or engineering/verification root causes. Update existing skills in place when possible, verify via `mochi ext search` and `mochi skill read`, and commit with Conventional Commits. If nothing reusable exists, call `done(\"no-op\")`.\n- Ephemeral extensions dir: `{}`\n- Read-only specifier log: `{spec_display}`\n- Read-only subconversations dir: `{}`\n- Read-only probes dir: `{}`\n- Recent git log:\n{}",
        ext_dir.display(), cfg.ephemeral_extensions_dir().display(), subconvs.display(), probes_dir.display(), format_recent_git(&data_dir, 10),
    );
    let summary = run_enhancer_loop(cfg, llm, &prompt, Sender::User, false, ro_paths).await?;
    let _ = git_commit_if_dirty(&ext_dir, "feat(extensions): persist /learn session lessons");
    let head_after = git_stdout(&ext_dir, &["rev-parse", "--short", "HEAD"]);
    if head_after != head_before {
        let subj = git_stdout(&ext_dir, &["log", "-1", "--format=%s"]).unwrap_or_else(|| summary.clone());
        Ok(format!("Learned ({}): {subj}", head_after.unwrap_or_default()))
    } else { Ok(format!("No skill changes ({summary})")) }
}
