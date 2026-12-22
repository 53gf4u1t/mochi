//! Conversational per-Probe `Hardener` actor (RO workspace + RO `probes/` incl. `private/`).

use crate::{
    agent_bridge::{AgentBridge, BridgeRole, ProbeRunHandler},
    agent_runtime::{
        CommonToolOutcome, FreehandDriver, RejectedCallBreaker, StepChecklist, StepItem,
        close_skipped_calls, collect_bash_batch, dispatch_common_tool, flush_breaker_redirect,
        record_bash_batch_results, run_llm_turn,
    },
    config::MochiConfig, envelope::Sender, ext_router::AgentRole, ext_runtime::AgentExtensions,
    llm::{LlmClient, ResourceMeter, ToolChoice, now_unix_ms},
    probe_runner::{capture_baseline_rev, verify_probe_baseline},
    prompts::hardener_system_prompt, rust_probe::discover_probes_in_dir_caged,
    sandbox::{PermissionApprover, SandboxPolicy}, session::SessionStore,
    system_log::{self, SystemEventKind}, tools::hardener_tools, transcript::Transcript,
};
use anyhow::{Result, anyhow};
use std::{path::PathBuf, sync::Arc};

pub type HardenerStepsCb<'a> = &'a (dyn Fn(&str, Vec<StepItem>) + Send + Sync);

pub struct HardenerSession {
    config: MochiConfig, llm: Arc<dyn LlmClient>, approver: Option<Arc<dyn PermissionApprover>>,
    session_seq: usize, active_slug: Option<String>, transcript: Option<Transcript>,
    meter: Option<ResourceMeter>, turns_since_publish: usize, checklist: StepChecklist,
}

impl HardenerSession {
    pub fn new(config: MochiConfig, llm: Arc<dyn LlmClient>, approver: Option<Arc<dyn PermissionApprover>>) -> Self {
        Self { config, llm, approver, session_seq: 0, active_slug: None, transcript: None, meter: None, turns_since_publish: 0, checklist: StepChecklist::new() }
    }
    pub fn turns_since_publish(&self) -> usize { self.turns_since_publish }
    pub fn set_approver(&mut self, approver: Arc<dyn PermissionApprover>) { self.approver = Some(approver); }
    pub fn update_runtime(&mut self, config: MochiConfig, llm: Arc<dyn LlmClient>) { self.config = config; self.llm = llm; }
    pub fn checklist(&self) -> StepChecklist { self.checklist.clone() }
    pub fn active_slug(&self) -> Option<&str> { self.active_slug.as_deref() }

    /// Starts fresh for the next Probe (called automatically after `publish_probe` or on `reset: true`).
    pub fn reset(&mut self) {
        self.active_slug = None; self.transcript = None; self.meter = None;
        self.turns_since_publish = 0; self.checklist.clear();
    }

    pub fn status_line(&self) -> String {
        let (slug, steps) = (self.active_slug.as_deref().unwrap_or("idle"), self.checklist.format_compact());
        if steps.is_empty() { format!("Hardener ({slug}): {} exchange(s)", self.turns_since_publish) }
        else { format!("Hardener ({slug}): {} exchange(s)\n{steps}", self.turns_since_publish) }
    }

    /// Runs Hardener synchronously until it produces its concise ASD-STE100 reply (zero mid-run chatter).
    pub async fn send(&mut self, message: &str, reset: bool, preferred_slug: Option<&str>, on_steps: Option<HardenerStepsCb<'_>>) -> Result<(String, String)> {
        let message = message.trim();
        if message.is_empty() { return Err(anyhow!("`message` must be non-empty")); }
        if reset { self.reset(); }

        let probes_dir = self.config.probes_dir();
        for d in [probes_dir.clone(), self.config.conv_scratchpad_dir(), self.config.project_scratchpad_dir()] { let _ = std::fs::create_dir_all(d); }

        if self.transcript.is_none() {
            self.session_seq += 1;
            let slug = preferred_slug.map(crate::session::sanitize_slug).filter(|s| !s.is_empty()).unwrap_or_else(|| format!("probe-{}", self.session_seq));
            let tpath = self.config.hardener_transcript_path(&slug);
            if let (Some(pid), Some(cid)) = (&self.config.project_id, &self.config.conversation_id)
                && let Some(store) = SessionStore::from_project_data_dir(&self.config.project_data_dir)
            {
                let _ = store.register_subconversation(pid, cid, &format!("hardener:{slug}"), "hardener", &format!("subconversations/hardeners/{slug}.jsonl"));
            }
            let full_log = Transcript::full_log_path_for(&tpath).to_string_lossy().into_owned();
            let sys = hardener_system_prompt(
                &self.config.workspace_dir.display().to_string(), &probes_dir.display().to_string(),
                &self.config.conv_scratchpad_dir().display().to_string(), &self.config.project_scratchpad_dir().display().to_string(),
                &self.config.extensions_dir().display().to_string(), &self.config.ephemeral_extensions_dir().display().to_string(),
                Some(&full_log),
            );
            self.transcript = Some(Transcript::new(sys, Some(tpath))?);
            self.meter = Some(ResourceMeter::new(self.config.max_specifier_turns, self.config.effective_context_budget(None)).with_compaction_ratio(0.75));
            self.active_slug = Some(slug); self.checklist.clear();
        }

        let slug = self.active_slug.clone().unwrap_or_else(|| "probe".into());
        let ext = AgentExtensions::load_for_config_with_approver(&self.config, AgentRole::Hardener, self.approver.clone());
        let _bridge = AgentBridge::start(
            &self.config, BridgeRole::Hardener { probes_dir: probes_dir.clone() },
            Some(ext.clone()), Some(make_baseline_probe_run_handler(self.config.clone())),
        ).await.ok();

        let (transcript, meter) = (self.transcript.as_mut().expect("initialized"), self.meter.as_mut().expect("initialized"));
        let mut ro_paths: Vec<PathBuf> = vec![probes_dir.clone()];
        if let Some(fl) = transcript.full_log_path() { ro_paths.push(fl.to_path_buf()); }
        let mut policy = SandboxPolicy::from_config(&self.config).with_workspace_readonly(true)
            .with_protected_probe_dir(probes_dir).with_extra_readonly_paths(ro_paths).with_extensions_from_config(&self.config, false);
        if let Some(b) = &_bridge { policy = policy.with_bridge(b.addr_string(), b.port(), b.token().to_string()); }

        let model = self.config.hardener_model.clone();
        let mut drv = FreehandDriver::new(&self.config.workspace_dir, self.config.max_timeout_sec, meter.context_limit, 0.75, policy, self.approver.clone(), None);
        drv.resolve_dynamic_context(&self.config, self.llm.as_ref(), &model, false, meter).await;

        let (tools, sid) = (hardener_tools(), self.config.session_id("hardener", &slug));
        let instructions = ext.augment_for_bash(transcript.instructions().to_string()).await;
        transcript.sync_meter(meter);
        transcript.push_sender_message(Sender::Specifier, None, message, Some(&meter.format()), now_unix_ms())?;

        let max_steps = crate::config::effective_step_limit(self.config.max_specifier_turns).min(48);
        let (mut breaker, mut parse_errs) = (RejectedCallBreaker::default(), 0usize);

        for step in 1..=max_steps {
            let turn_num = meter.turn + 1;
            let turn = run_llm_turn(&drv, transcript, meter, self.llm.as_ref(), &model, &instructions, &tools, ToolChoice::Auto, &sid, "hardener", turn_num, None).await?;
            system_log::emit(self.config.project_id.as_deref(), self.config.conversation_id.as_deref(), SystemEventKind::AgentTurn {
                agent: "hardener".into(), session_id: sid.clone(), turn: turn_num, context_tokens: meter.context_tokens, context_limit: meter.context_limit,
            });
            let (resp, mut calls) = (turn.resp, turn.calls);
            if calls.is_empty() {
                let txt = resp.output_text().trim().to_string();
                if resp.incomplete_reason.is_some() || txt.is_empty() {
                    parse_errs += 1;
                    if parse_errs > 4 { return Err(anyhow!("Hardener exceeded empty/truncated response retry limit")); }
                    transcript.sync_meter(meter);
                    transcript.push_system_notice("Previous response was empty or truncated. Emit tool calls or your concise ASD-STE100 review.", Some(&meter.format()))?;
                    continue;
                }
                self.turns_since_publish += 1;
                return Ok((slug, txt));
            }
            parse_errs = 0;
            calls.sort_by_key(|(_, n, _)| match n.as_str() { "mark_prunable" => 0u8, "update_steps" => 1u8, _ => 2u8 });
            let (mut pending_redirect, mut idx) = (None::<String>, 0usize);
            while idx < calls.len() {
                if calls[idx].1 == "bash" {
                    let col = match collect_bash_batch(&calls, &mut idx, None, &mut breaker, &mut pending_redirect, transcript, meter) {
                        Ok(c) => c,
                        Err(e) => { let _ = close_skipped_calls(&calls[idx..], &format!("aborted: {e}"), transcript); return Err(e); }
                    };
                    if let Some(msg) = col.aborted { close_skipped_calls(&calls[idx..], &msg, transcript)?; return Err(anyhow!("Hardener {msg}")); }
                    if !col.batch.is_empty() {
                        let res = drv.exec_bash_batch("hardener", &self.config, &col.batch).await;
                        if let Some(msg) = record_bash_batch_results(col.batch, col.raw_args, res, &mut breaker, &mut pending_redirect, transcript, meter, |_, _, o| o)? {
                            close_skipped_calls(&calls[idx..], &msg, transcript)?; return Err(anyhow!("Hardener {msg}"));
                        }
                    }
                    continue;
                }
                let (cid, name, raw_args) = &calls[idx]; idx += 1;
                match dispatch_common_tool(cid, name, raw_args, None, Some(&self.checklist), &mut breaker, &mut pending_redirect, None, None, transcript, meter)? {
                    CommonToolOutcome::Aborted(msg) => { close_skipped_calls(&calls[idx..], &msg, transcript)?; return Err(anyhow!("Hardener {msg}")); }
                    CommonToolOutcome::Handled { .. } => if name == "update_steps" && let Some(cb) = on_steps { cb(&slug, self.checklist.snapshot()); },
                    CommonToolOutcome::NotHandled => {
                        transcript.sync_meter(meter);
                        transcript.push_tagged_tool_output(cid, &format!("Unknown tool `{name}`."), Some(meter))?;
                        if let Some(msg) = breaker.track_rejection(name, raw_args, &mut pending_redirect) {
                            close_skipped_calls(&calls[idx..], &msg, transcript)?; return Err(anyhow!("Hardener {msg}"));
                        }
                    }
                }
            }
            flush_breaker_redirect(pending_redirect, transcript, meter)?;
            if step == max_steps { self.turns_since_publish += 1; return Ok((slug, "Hardener reached step limit without final summary.".into())); }
        }
        self.turns_since_publish += 1;
        Ok((slug, "Hardener completed.".into()))
    }
}

/// Shared `mochi probe run` bridge handler for RO agents (`Specifier` & `Hardener`):
/// compiles Probe(s) from `probes_dir` and runs them against a throwaway copy of the unmodified baseline.
pub(crate) fn make_baseline_probe_run_handler(config: MochiConfig) -> ProbeRunHandler {
    Arc::new(move |probe_filter: Option<String>, _json: bool| {
        let cfg = config.clone();
        Box::pin(async move {
            let (probes_dir, cache_bins, spill) = (cfg.probes_dir(), cfg.cache_dir.join("probe_bins"), cfg.tool_outputs_dir());
            let selected = if let Some(filter) = probe_filter.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                let target_dir = probes_dir.join(filter);
                if !target_dir.is_dir() { return Err(anyhow!("probe folder `{filter}` not found in {}", probes_dir.display())); }
                vec![(target_dir.clone(), crate::rust_probe::load_rust_probe_async_caged(target_dir, cache_bins, Some(spill), cfg.sandbox_enabled).await?)]
            } else {
                let (pd, cb, sb) = (probes_dir.clone(), cache_bins, cfg.sandbox_enabled);
                tokio::task::spawn_blocking(move || discover_probes_in_dir_caged(&pd, &cb, sb)).await??
            };
            if selected.is_empty() { return Err(anyhow!("no matching probes found in {}", probes_dir.display())); }
            let (scratch, rev, mut out) = (cfg.conv_scratchpad_dir().join("baseline_runs"), capture_baseline_rev(&cfg.workspace_dir), String::new());
            for (_, spec) in &selected {
                out.push_str(&verify_probe_baseline(&cfg, spec, &scratch, rev.as_deref(), None).await?.summary);
                if !out.ends_with('\n') { out.push('\n'); }
            }
            Ok(out)
        })
    })
}
