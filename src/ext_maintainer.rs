use crate::{
    agent_bridge::AgentBridge,
    agent_runtime::{
        CommonToolOutcome, ContextGate, PlanGate, RejectedCallBreaker, close_skipped_calls,
        collect_bash_batch, dispatch_common_tool, drain_web_notifications, flush_breaker_redirect,
        push_web_notification, record_bash_batch_results, run_llm_turn,
    },
    config::{MochiConfig, load_persona},
    envelope::{Entity, EnvelopeEvent, EnvelopeMeta, ReplyChannel, parse_envelope},
    ext_router::AgentRole,
    ext_runtime::AgentExtensions,
    ext_store::{ensure_extensions_repo, git_commit_if_dirty, git_history},
    freehand::FreehandDriver,
    llm::{LlmClient, MessageRole, ResourceMeter, ResponseItem, ToolChoice, TranscriptRecord, now_unix_ms},
    prompts::{
        envelope_protocol_rule, extensions_workspace_rule, extract_json_value,
        freehand_pruning_rule, iterative_pacing_rule, peers_legend, persona_block,
        planning_protocol_rule, reactive_tool_execution_rule, ste100_style_rule,
    },
    protocol::DelegationPacket,
    sandbox::SandboxPolicy,
    system_log::{self, SystemEventKind},
    tool_guard::{AgentReceipt, GuardAgent, GuardContext, guard_done, record_stage1_block},
    tools::system_enhancer_tools,
    transcript::Transcript,
    web_research::{WebResearchManager, WebToolkit, is_web_research_tool, sleep_until_next_result},
};
use anyhow::{Context, Result};
use std::{
    fs,
    io::{BufRead, BufReader, Read},
    path::{Path, PathBuf},
    process::Command,
    sync::Arc,
};

pub const EXT_TOOL_PREFIX: &str = "[ExtensionUpdate]: ";
const MAX_INSPECT_BYTES: u64 = 8 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct PostTaskEvolutionTrigger {
    pub probes_passed: bool,
    pub summary: String,
    pub exploiter_rounds: usize,
    pub appeal_count: usize,
    pub web_research_used: bool,
    pub user_feedback_turns: usize,
    pub used_extensions: Vec<String>,
    pub ephemeral_dir: PathBuf,
    pub conversation_dir: PathBuf,
}

impl PostTaskEvolutionTrigger {
    pub fn from_conversation(cfg: &MochiConfig, probes_passed: bool, summary: String, appeal_count: usize) -> Self {
        let companion_path = cfg.companion_transcript_path();
        let companion_full = Transcript::full_log_path_for(&companion_path);
        let companion_src = if companion_full.is_file() { &companion_full } else { &companion_path };
        let subconvs = cfg.conversation_dir.join("subconversations");
        Self {
            probes_passed, summary, appeal_count,
            exploiter_rounds: count_exploiter_bypass_rounds(&subconvs),
            web_research_used: dir_has_any_files(&cfg.research_dir()),
            user_feedback_turns: count_user_turns_bounded(companion_src).saturating_sub(1),
            used_extensions: detect_used_persistent_skills(&cfg.resolved_data_dir(), &subconvs),
            ephemeral_dir: cfg.ephemeral_extensions_dir(),
            conversation_dir: cfg.conversation_dir.clone(),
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
                Some(env) => Entity::parse_label(&env.from) == Some(Entity::User),
                None => rec.meta.as_ref().and_then(|m| m.from.as_deref()).is_none_or(|f| f == "user"),
            };
            if is_user { count += 1; }
        }
    });
    count
}

fn count_exploiter_bypass_rounds(subconvs_dir: &Path) -> usize {
    let Ok(rd) = fs::read_dir(subconvs_dir) else { return 0 };
    let mut rounds = 0usize;
    for ent in rd.flatten() {
        let p = ent.path();
        let Some(name) = p.file_name().and_then(|s| s.to_str()) else { continue };
        if !p.is_file() || !name.starts_with("exploiter_") || !name.ends_with(".jsonl") || name.ends_with("_full.jsonl") { continue; }
        for_each_transcript_record(&p, |rec| {
            if let ResponseItem::FunctionCall { name, .. } = rec.item
                && matches!(name.as_str(), "report_false_output_accepted" | "report_broken_impl_accepted" | "report_valid_output_rejected")
            {
                rounds += 1;
            }
        });
    }
    rounds
}

fn has_token_boundary(haystack: &str, needle: &str) -> bool {
    let is_word = |b: u8| matches!(b, b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'-' | b'_');
    let bytes = haystack.as_bytes();
    let mut start = 0usize;
    while let Some(rel) = haystack[start..].find(needle) {
        let (idx, end) = (start + rel, start + rel + needle.len());
        if (idx == 0 || !is_word(bytes[idx - 1])) && (end == bytes.len() || !is_word(bytes[end])) { return true; }
        start = idx + needle.len().max(1);
    }
    false
}

fn detect_used_persistent_skills(data_dir: &Path, subconvs_dir: &Path) -> Vec<String> {
    let Ok(rd) = fs::read_dir(data_dir.join("extensions").join("skills")) else { return Vec::new() };
    let skill_names: Vec<String> = rd.flatten().filter(|e| e.path().is_dir())
        .filter_map(|e| e.file_name().to_str().map(String::from)).filter(|n| !n.starts_with('.')).collect();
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
                if tool == "read_skill" {
                    if let Some(sn) = args.get("name").and_then(|v| v.as_str()) && skill_names.iter().any(|k| k == sn) {
                        found.insert(sn.to_string());
                    }
                } else if tool == "bash" && let Some(cmd) = args.get("command").and_then(|v| v.as_str()) {
                    for sn in &skill_names {
                        if !found.contains(sn) && (has_token_boundary(cmd, &format!("skills/{sn}"))
                            || has_token_boundary(cmd, &format!("mochi skill read {sn}")))
                        {
                            found.insert(sn.clone());
                        }
                    }
                }
            });
        }
    }
    found.into_iter().collect()
}

fn dir_has_any_files(dir: &Path) -> bool {
    walkdir::WalkDir::new(dir).follow_links(false).into_iter().flatten().any(|e| e.file_type().is_file())
}

fn git_stdout(ext_dir: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new("git").args(args).current_dir(ext_dir)
        .env("GIT_CONFIG_GLOBAL", "/dev/null").env("GIT_CONFIG_NOSYSTEM", "1").output().ok()?;
    if !out.status.success() { return None; }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (!s.is_empty()).then_some(s)
}

pub fn should_run_post_task_evolution(cfg: &MochiConfig, trigger: &PostTaskEvolutionTrigger) -> bool {
    if !cfg.extensions_settings.auto_evolve { return false; }
    if trigger.probes_passed {
        dir_has_any_files(&trigger.ephemeral_dir) || trigger.exploiter_rounds > 0 || trigger.appeal_count > 0
            || trigger.web_research_used || trigger.user_feedback_turns > 0
    } else {
        let has_non_init = git_history(&cfg.resolved_data_dir(), 4).iter().any(|c| {
            !c.subject.starts_with("chore(ext): initialize") && !c.subject.starts_with("chore(init):")
        });
        !trigger.used_extensions.is_empty() && has_non_init
    }
}

fn enhancer_model(cfg: &MochiConfig) -> &str {
    if !cfg.enhancer_model.trim().is_empty() { &cfg.enhancer_model } else { &cfg.specifier_model }
}

fn system_enhancer_prompt(persona: &str, workspace_dir: &str, ext_dir: &str, eph_dir: &str, web_enabled: bool, full_tx: Option<&str>) -> String {
    let ch = ReplyChannel::RuntimeToolsOnly { recipient: Entity::SystemEnhancer };
    format!(
        "You are Mochi's SystemEnhancer. Own Mochi's git-versioned extensions repo (`{ext_dir}`) and review ephemeral extensions (`{eph_dir}`). Workspace (`{workspace_dir}`) and shared skill folders are read-only.\n\
         {}\n{}\n\
         {}\n{}\n{}\n{}\n\
         Role slices (`roles/<role>.md`): `companion` (alignment/Q&A only, no code), `specifier` (invariants/Probes), `exploiter` (adversarial checks), `executor` (workflows/tooling), `fact_agent` (RO lookup).\n\
         Curation & `/learn` workflow:\n\
         1. Triage: keep ONLY repeatable, evidence-backed lessons (user corrections, setup/tooling gotchas, recurring root causes). Skip one-off details and hollow rules ('be careful').\n\
         2. Deduplicate: run `mochi ext search` and inspect `skills/*/SKILL.md` first. Update existing skills in place (pruning stale lines) instead of creating duplicates.\n\
         3. External installs: fetch FULL upstream files into `/tmp` and audit for injection, exfiltration, or destructive commands before adapting.\n\
         4. Routing: write YAML frontmatter (`name` == folder, symptom/tool-rich `description` for FTS5 `task_hints`, `metadata.mochi_agents`) + `roles/*.md` slices + dated (`YYYY-MM`) tool baselines.\n\
         5. Verify & commit: check `mochi ext search`, `mochi skill read <name>`, and `git diff`; commit via Conventional Commits (`feat/fix/adapt/revert(skill|mcp/<name>): ...`).\n\
         Failed tasks: NEVER promote new skills; `git revert --no-edit <sha>` only when transcripts prove a regression.\n\
         Call `done(summary)` (or `done(\"no-op: <why>\")` when no reusable change applies).\n\
         {}\n{}{}",
        peers_legend(Entity::SystemEnhancer), envelope_protocol_rule(ch),
        planning_protocol_rule(Entity::SystemEnhancer), freehand_pruning_rule(full_tx), reactive_tool_execution_rule(true, web_enabled),
        iterative_pacing_rule(),
        extensions_workspace_rule(ext_dir, eph_dir, true), ste100_style_rule(80, None), persona_block(persona),
    )
}

#[allow(clippy::too_many_arguments)]
async fn run_enhancer_loop(
    cfg: &MochiConfig, llm: Arc<dyn LlmClient>, prompt: &str, contract_toml: &str,
    prohibitions: Vec<String>, from: Entity, event: EnvelopeEvent, allow_web_and_net: bool,
    mut extra_ro_paths: Vec<PathBuf>,
) -> Result<String> {
    let data_dir = cfg.resolved_data_dir();
    let ext_dir = ensure_extensions_repo(&data_dir).context("initialize Mochi extensions git repo")?;
    let eph_dir = cfg.ephemeral_extensions_dir();
    let _ = fs::create_dir_all(&eph_dir);
    let web_enabled = allow_web_and_net && cfg.web_research_enabled;
    let log_path = data_dir.join("extensions_enhancer.jsonl");
    let full_log_str = Transcript::full_log_path_for(&log_path).to_string_lossy().into_owned();
    let ext_rt = AgentExtensions::load_for_config(cfg, AgentRole::Specifier);
    let bridge = AgentBridge::start(cfg, crate::agent_bridge::BridgeRole::Helper { workspace_writable: false }, Some(ext_rt.clone()), None).await.ok();
    let sys = ext_rt.augment_for_bash(system_enhancer_prompt(
        &load_persona(&cfg.persona_path), &cfg.workspace_dir.display().to_string(),
        &ext_dir.display().to_string(), &eph_dir.display().to_string(), web_enabled, Some(&full_log_str),
    )).await;
    let mut transcript = Transcript::load_or_new(sys.clone(), Some(log_path))?
        .with_reply_channel(ReplyChannel::RuntimeToolsOnly { recipient: Entity::SystemEnhancer });
    if let Some(fl) = transcript.full_log_path() { extra_ro_paths.push(fl.to_path_buf()); }

    let run_cwd = if allow_web_and_net { ext_dir.clone() } else { cfg.workspace_dir.clone() };
    let mut base_cfg = cfg.clone();
    base_cfg.workspace_dir = run_cwd.clone();
    let mut policy = SandboxPolicy::from_config(&base_cfg)
        .with_workspace_readonly(!allow_web_and_net)
        .with_protected_probe_dir(cfg.probes_dir())
        .with_protected_repo_root(cfg.workspace_dir.clone())
        .with_extensions_from_config(cfg, true)
        .with_extra_readonly_paths(extra_ro_paths);
    if web_enabled { policy.set_allow_network(true); }
    if let Some(b) = &bridge { policy = policy.with_bridge(b.addr_string(), b.port(), b.token().to_string()); }

    let model = enhancer_model(cfg).to_string();
    let ctx_limit = cfg.effective_context_budget(None);
    let max_steps = crate::config::effective_step_limit(cfg.max_executor_turns);
    let mut meter = ResourceMeter::new(cfg.max_executor_turns, ctx_limit).with_compaction_ratio(0.75);
    let mut drv = FreehandDriver::new(&run_cwd, cfg.max_timeout_sec.min(180), ctx_limit, 0.75, policy, None, None);
    drv.resolve_dynamic_context(cfg, llm.as_ref(), &model, false, &mut meter).await;

    let active_prohibs = GuardContext {
        contract_toml: contract_toml.to_string(),
        prohibitions,
        ..Default::default()
    }.active_prohibitions();
    let mut web = web_enabled.then(|| {
        let tk = WebToolkit::new(data_dir.clone(), cfg.web_search_port, cfg.web_search_url.clone());
        WebResearchManager::new(Arc::clone(&llm), cfg.research_model.clone(), tk, Some(cfg.research_dir()))
            .with_config(cfg.clone())
            .with_session_prefix(cfg.project_session_id("web_research", "system_enhancer"))
            .with_max_steps(cfg.max_specifier_turns)
            .with_prohibitions(active_prohibs.clone())
    });
    let tools = system_enhancer_tools(web_enabled);
    let sid = cfg.project_session_id("system_enhancer", "main");
    transcript.sync_meter(&mut meter);
    transcript.push_envelope(from, event, prompt, EnvelopeMeta { meter: Some(meter.format()), ..Default::default() }, now_unix_ms())?;

    let mut final_summary = String::new();
    let mut receipt = AgentReceipt::default();
    let mut plan_gate = PlanGate::new(GuardAgent::SystemEnhancer, &cfg.conv_scratchpad_dir(), "enhancer");
    let mut context_gate = ContextGate::new(GuardAgent::SystemEnhancer);
    let mut breaker = RejectedCallBreaker::default();
    let mut parse_errs = 0usize;
    let full_tx_str = transcript.full_log_path().map(|p| p.display().to_string()).unwrap_or_default();

    let spill_dir = cfg.tool_outputs_dir();
    for step in 1..=max_steps {
        if let Some(w) = &mut web { drain_web_notifications(w, &mut transcript, Some(&spill_dir))?; }
        let choice = if web.as_ref().is_some_and(|w| w.active_count() > 0) { ToolChoice::Auto } else { ToolChoice::Required };
        let turn = run_llm_turn(&drv, &mut transcript, &mut meter, Some(&mut context_gate), llm.as_ref(), &model, &sys, &tools, choice, &sid, "system_enhancer", step, None).await?;
        let (resp, mut calls) = (turn.resp, turn.calls);
        calls.sort_by_key(|(_, n, _)| match n.as_str() { "mark_prunable" => 0u8, "plan" => 1u8, "done" => 3u8, _ => 2u8 });
        if calls.is_empty() {
            if let Some(w) = &mut web && w.active_count() > 0 && let Some(n) = sleep_until_next_result(w).await {
                push_web_notification(&mut transcript, &n, "", Some(&spill_dir))?;
                continue;
            }
            parse_errs += 1;
            if parse_errs > 5 {
                if let Some(w) = &mut web { w.kill_all(); }
                anyhow::bail!("SystemEnhancer exceeded empty/no-tool-call retry limit");
            }
            let notice = if resp.incomplete_reason.is_some() {
                "Previous response was truncated mid-output; keep reasoning concise and emit a tool call (`plan`, `bash`, or `done`) now."
            } else if plan_gate.version() == 0 {
                "Submit your structured plan via `plan` first — do not emit plain text without a tool call."
            } else if web_enabled {
                "Respond with a tool call (`plan`, `bash`, `web_research_*`, `mark_prunable`, or `done(summary)`) — plain text does not complete the task."
            } else {
                "Respond with a tool call (`plan`, `bash`, `mark_prunable`, or `done(summary)`) — plain text does not complete the task."
            };
            transcript.sync_meter(&mut meter);
            transcript.push_runtime_notice(EnvelopeEvent::RuntimeNotice, notice, Some(meter.format()))?;
            continue;
        }
        parse_errs = 0;
        let only_async = calls.iter().all(|(_, n, _)| is_web_research_tool(n));
        let (mut async_dispatched, mut done_hit, mut pending_redirect, mut idx) = (false, false, None::<String>, 0usize);
        let budget = meter.format();
        while idx < calls.len() {
            let gctx = GuardContext {
                contract_toml: contract_toml.to_string(),
                prohibitions: active_prohibs.clone(),
                full_transcript_path: full_tx_str.clone(),
                receipt: Some(receipt.clone()),
                ..Default::default()
            };
            if calls[idx].1 == "bash" {
                let col = match collect_bash_batch(&calls, &mut idx, llm.as_ref(), Some(&plan_gate), Some(&context_gate), &mut breaker, &mut pending_redirect, &mut transcript, &mut meter, &budget) {
                    Ok(c) => c,
                    Err(e) => { let _ = close_skipped_calls(&calls[idx..], &format!("aborted on error: {e}"), &mut transcript); return Err(e); }
                };
                if let Some(msg) = col.aborted { close_skipped_calls(&calls[idx..], &msg, &mut transcript)?; anyhow::bail!("SystemEnhancer {msg}"); }
                if !col.batch.is_empty() {
                    let res = drv.exec_guarded_bash_batch(GuardAgent::SystemEnhancer, cfg, llm.as_ref(), &gctx, &mut receipt, &col.batch).await;
                    match record_bash_batch_results(col.batch, col.raw_args, res, Some(&mut plan_gate), &mut breaker, &mut pending_redirect, &mut transcript, &mut meter, &budget, |_, _, o| o) {
                        Ok(Some(msg)) => {
                            close_skipped_calls(&calls[idx..], &msg, &mut transcript)?;
                            anyhow::bail!("SystemEnhancer {msg}");
                        }
                        Ok(None) => {}
                        Err(e) => {
                            let _ = close_skipped_calls(&calls[idx..], &format!("aborted on error: {e}"), &mut transcript);
                            return Err(e);
                        }
                    }
                }
                continue;
            }
            let (cid, name, raw_args) = &calls[idx];
            idx += 1;
            // Allow clean no-op `done("no-op...")` after recon without forcing a pointless Turn-2 edit plan.
            let bypass_noop_plan = name == "done" && !allow_web_and_net && plan_gate.version() >= 1
                && extract_json_value(raw_args).ok().and_then(|v| v.get("summary").and_then(|s| s.as_str()).map(|s| s.trim().to_ascii_lowercase().starts_with("no-op"))).unwrap_or(false)
                && tokio::process::Command::new("git").args(["-c", "safe.directory=*"]).arg("-C").arg(&ext_dir).args(["status", "--short"]).output().await.ok().is_some_and(|o| String::from_utf8_lossy(&o.stdout).trim().is_empty());
            let gate_for_call = (!bypass_noop_plan).then_some(&mut plan_gate);
            match dispatch_common_tool(
                GuardAgent::SystemEnhancer, cfg, llm.as_ref(), &gctx, cid, name, raw_args,
                gate_for_call, Some(&mut context_gate), &mut breaker, &mut pending_redirect,
                web.as_mut(), None, &mut transcript, &mut meter,
            ).await {
                Ok(CommonToolOutcome::Aborted(msg)) => { close_skipped_calls(&calls[idx..], &msg, &mut transcript)?; anyhow::bail!("SystemEnhancer {msg}"); }
                Ok(CommonToolOutcome::Handled { async_dispatched: d }) => { async_dispatched |= d; continue; }
                Ok(CommonToolOutcome::NotHandled) => {}
                Err(e) => {
                    let _ = close_skipped_calls(&calls[idx..], &format!("aborted on error: {e}"), &mut transcript);
                    return Err(e);
                }
            }
            if name == "done" {
                let parsed = extract_json_value(raw_args).ok()
                    .filter(|v| v.is_object() && v.get("_truncated_invalid_json").and_then(serde_json::Value::as_bool) != Some(true));
                let Some(v) = parsed else {
                    let fb = record_stage1_block(llm.as_ref(), GuardAgent::SystemEnhancer, "done", "invalid_json", "Blocked [invalid_json]: Invalid JSON arguments for `done`.".into(), "").feedback;
                    transcript.sync_meter(&mut meter);
                    transcript.push(ResponseItem::function_call_output(cid.clone(), format!("{fb}\n{}", meter.format())))?;
                    if let Some(msg) = breaker.track_rejection("done", raw_args, &mut pending_redirect) {
                        close_skipped_calls(&calls[idx..], &msg, &mut transcript)?;
                        anyhow::bail!("SystemEnhancer {msg}");
                    }
                    continue;
                };
                let summary = v.get("summary").and_then(|s| s.as_str()).unwrap_or("").trim();
                let git_st = tokio::process::Command::new("git").args(["-c", "safe.directory=*"]).arg("-C").arg(&ext_dir).args(["status", "--short"]).output().await
                    .map(|o| String::from_utf8_lossy(&o.stdout).to_string()).unwrap_or_default();
                let gv = guard_done(GuardAgent::SystemEnhancer, cfg, llm.as_ref(), &gctx, summary, &git_st).await;
                if !gv.passed {
                    transcript.sync_meter(&mut meter);
                    transcript.push(ResponseItem::function_call_output(cid.clone(), format!("{}\n{}", gv.feedback, meter.format())))?;
                    if let Some(msg) = breaker.track_rejection("done", raw_args, &mut pending_redirect) {
                        close_skipped_calls(&calls[idx..], &msg, &mut transcript)?;
                        anyhow::bail!("SystemEnhancer {msg}");
                    }
                    continue;
                }
                breaker.record_progress();
                final_summary = summary.to_string();
                system_log::emit(cfg.project_id.as_deref(), cfg.conversation_id.as_deref(), SystemEventKind::ExtensionEvent {
                    action: "enhancer_done".into(), kind: "extensions".into(), name: ext_dir.display().to_string(),
                    ok: true, detail: final_summary.chars().take(180).collect(),
                });
                transcript.push(ResponseItem::function_call_output(cid.clone(), "ok"))?;
                close_skipped_calls(&calls[idx..], "extension task completed via done", &mut transcript)?;
                done_hit = true;
                break;
            } else {
                transcript.sync_meter(&mut meter);
                transcript.push(ResponseItem::function_call_output(cid.clone(), format!("Unknown tool `{name}`.\n{}", meter.format())))?;
                if let Some(msg) = breaker.track_rejection(name, raw_args, &mut pending_redirect) {
                    close_skipped_calls(&calls[idx..], &msg, &mut transcript)?;
                    anyhow::bail!("SystemEnhancer {msg}");
                }
            }
        }
        if done_hit { break; }
        flush_breaker_redirect(pending_redirect, &mut transcript, &mut meter)?;
        if only_async && async_dispatched && let Some(w) = &mut web && w.active_count() > 0 && let Some(n) = sleep_until_next_result(w).await {
            push_web_notification(&mut transcript, &n, "", Some(&spill_dir))?;
        }
    }
    if let Some(w) = &mut web { w.kill_all(); }
    Ok(if final_summary.is_empty() { "SystemEnhancer finished without calling done.".into() } else { final_summary })
}

fn format_recent_git(data_dir: &Path, limit: usize) -> String {
    let lines: Vec<String> = git_history(data_dir, limit).into_iter().map(|c| format!("- {} {} ({})", c.sha, c.subject, c.date)).collect();
    if lines.is_empty() { "(none yet)".into() } else { lines.join("\n") }
}

pub async fn run_extension_request(cfg: &MochiConfig, llm: Arc<dyn LlmClient>, request: &str) -> Result<String> {
    let data_dir = cfg.resolved_data_dir();
    let ext_dir = ensure_extensions_repo(&data_dir)?;
    let raw_toml = request.trim();
    let prohibitions = DelegationPacket::from_toml_str(raw_toml)
        .map(|p| p.boundaries.prohibitions)
        .unwrap_or_default();
    let prompt = format!("User extension request:\n{request}\n\nMochi extensions repo: `{}`\nRecent git history:\n{}", ext_dir.display(), format_recent_git(&data_dir, 6));
    let summary = run_enhancer_loop(cfg, llm, &prompt, raw_toml, prohibitions, Entity::Companion, EnvelopeEvent::Delegation, true, Vec::new()).await?;
    let _ = git_commit_if_dirty(&ext_dir, "adapt(extensions): apply requested extension update");
    Ok(summary)
}

pub async fn run_post_task_evolution(cfg: &MochiConfig, llm: Arc<dyn LlmClient>, trigger: PostTaskEvolutionTrigger) -> Result<Option<String>> {
    if !should_run_post_task_evolution(cfg, &trigger) { return Ok(None); }
    let data_dir = cfg.resolved_data_dir();
    let ext_dir = ensure_extensions_repo(&data_dir)?;
    let head_before = git_stdout(&ext_dir, &["rev-parse", "--short", "HEAD"]);
    let (subconvs, probes_dir, companion_log) = (trigger.conversation_dir.join("subconversations"), trigger.conversation_dir.join("probes"), trigger.conversation_dir.join("companion.jsonl"));
    let companion_full = Transcript::full_log_path_for(&companion_log);
    let ro_paths: Vec<PathBuf> = [&subconvs, &probes_dir, &companion_full, &companion_log].into_iter().filter(|p| p.exists()).cloned().collect();
    let mode_directive = if trigger.probes_passed {
        "Task outcome: PROBES PASSED (verified). Inspect ephemeral extensions, `*_full.jsonl` agent transcripts, Probes, and companion user-feedback logs. Apply strict curation—never promote one-off task scripts or noisy clutter. Run counterfactual causal reflection: trace the process root cause behind struggles, bypasses, appeals, or user critiques. Reject hollow willpower rules ('be more critical'). Distill limitation traps and dated (`YYYY-MM`) proven vs underperforming tools as open baselines, never rigid lock-in. Promote or refine skills inside `$MOCHI_EXTENSIONS_DIR` with Conventional Commits (`feat(...)` / `fix(...)`) only when reusable. Otherwise make zero changes and call `done(\"no-op\")`."
    } else {
        "Task outcome: PROBES FAILED (unverified). DO NOT promote any new skills or unverified workflows! Inspect whether a recent commit in `$MOCHI_EXTENSIONS_DIR` actively misled the agents and caused the failure. Only if proven by transcript evidence, run `git revert --no-edit <sha>` (or commit a clean `revert(...)` fix). Otherwise make zero changes and call `done(\"no-op\")`."
    };
    let companion_display = if companion_full.is_file() { companion_full.display().to_string() } else if companion_log.is_file() { companion_log.display().to_string() } else { "(none)".into() };
    let used_str = if trigger.used_extensions.is_empty() { "(none)".into() } else { trigger.used_extensions.join(", ") };
    let prompt = format!(
        "Post-task self-improvement review:\n{mode_directive}\n\
         - Summary: {}\n- Exploiter rounds: {} | Appeals: {} | Web research used: {} | User feedback turns: {}\n\
         - Used extensions: {used_str}\n- Ephemeral extensions dir: `{}`\n- Read-only transcripts dir: `{}`\n\
         - Read-only companion log: `{companion_display}`\n- Read-only probes dir: `{}`\n- Recent extensions git log:\n{}",
        trigger.summary, trigger.exploiter_rounds, trigger.appeal_count, trigger.web_research_used, trigger.user_feedback_turns,
        trigger.ephemeral_dir.display(), subconvs.display(), probes_dir.display(), format_recent_git(&data_dir, 10),
    );
    let summary = run_enhancer_loop(cfg, llm, &prompt, &prompt, Vec::new(), Entity::MochiRuntime, EnvelopeEvent::Delegation, false, ro_paths).await?;
    if trigger.probes_passed { let _ = git_commit_if_dirty(&ext_dir, "feat(extensions): promote verified post-task learning"); }
    let head_after = git_stdout(&ext_dir, &["rev-parse", "--short", "HEAD"]);
    if head_after != head_before {
        let subj = git_stdout(&ext_dir, &["log", "-1", "--format=%s"]).unwrap_or(summary);
        Ok(Some(format!("Extensions updated ({}): {subj}", head_after.unwrap_or_default())))
    } else {
        Ok(None)
    }
}

/// Explicit user-invoked `/learn` (`mochi learn [focus]`) entrypoint: inspects the current
/// conversation's full read-only transcripts, Probes, and ephemeral extensions, then distills
/// repeatable user corrections and hard-won setup/tooling lessons into persistent skills.
pub async fn run_learn_from_conversation(cfg: &MochiConfig, llm: Arc<dyn LlmClient>, focus: Option<&str>) -> Result<String> {
    let data_dir = cfg.resolved_data_dir();
    let ext_dir = ensure_extensions_repo(&data_dir)?;
    let head_before = git_stdout(&ext_dir, &["rev-parse", "--short", "HEAD"]);
    let conv_dir = &cfg.conversation_dir;
    let (subconvs, probes_dir, companion_log, eph_dir) = (
        conv_dir.join("subconversations"), conv_dir.join("probes"),
        cfg.companion_transcript_path(), cfg.ephemeral_extensions_dir(),
    );
    let companion_full = Transcript::full_log_path_for(&companion_log);
    let ro_paths: Vec<PathBuf> = [&subconvs, &probes_dir, &companion_full, &companion_log].into_iter().filter(|p| p.exists()).cloned().collect();
    let companion_display = if companion_full.is_file() { companion_full.display().to_string() } else if companion_log.is_file() { companion_log.display().to_string() } else { "(none)".into() };
    let focus_line = focus.map(str::trim).filter(|s| !s.is_empty())
        .map(|s| format!("- User focus: {s}\n")).unwrap_or_default();
    let prompt = format!(
        "User invoked `/learn` to persist repeatable lessons from this conversation into Mochi's extensions repo (`{}`).\n\
         {focus_line}\
         Follow the 3-step `/learn` workflow:\n\
         1. Inspect the read-only conversation logs below for user corrections, non-obvious environment/setup discoveries, or generalizable engineering/verification root causes.\n\
         2. Search existing skills (`mochi ext search`) first; prefer updating an existing skill in place (pruning stale lines) over creating duplicates.\n\
         3. Write trigger-rich YAML frontmatter (`name`, `description`, `metadata.mochi_agents`) + concise `roles/*.md` slices where helpful, verify with `mochi ext search` & `mochi skill read`, and commit with Conventional Commits (`feat/fix(skill/<name>): ...`). If nothing reusable exists, make zero edits and call `done(\"no-op: <why>\")`.\n\
         - Ephemeral extensions dir: `{}`\n\
         - Read-only companion log: `{companion_display}`\n\
         - Read-only subconversations dir: `{}`\n\
         - Read-only probes dir: `{}`\n\
         - Recent extensions git log:\n{}",
        ext_dir.display(), eph_dir.display(), subconvs.display(), probes_dir.display(), format_recent_git(&data_dir, 10),
    );
    let summary = run_enhancer_loop(cfg, llm, &prompt, &prompt, Vec::new(), Entity::User, EnvelopeEvent::Delegation, false, ro_paths).await?;
    let _ = git_commit_if_dirty(&ext_dir, "feat(extensions): persist /learn session lessons");
    let head_after = git_stdout(&ext_dir, &["rev-parse", "--short", "HEAD"]);
    if head_after != head_before {
        let subj = git_stdout(&ext_dir, &["log", "-1", "--format=%s"]).unwrap_or_else(|| summary.clone());
        Ok(format!("Learned ({}): {subj}", head_after.unwrap_or_default()))
    } else {
        Ok(format!("No skill changes ({summary})"))
    }
}
