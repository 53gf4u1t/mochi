use crate::circuit::{Appeal, AppealResolution, ElaborationRequest, ElaborationResponse, SpecifierAdjudicator};
use crate::config::{MochiConfig, load_persona, validate_model_id};
use crate::ledger::LivingLedger;
use crate::llm::{ChatMessage, LlmClient, ResourceMeter};
use crate::probe::ProbeSpec;
use crate::prompts::{extract_json_value, specifier_adjudicate_prompt, specifier_system_prompt};
use crate::rust_probe::discover_probes_in_dir;
use crate::sandbox::{PermissionApprover, SandboxPolicy};
use crate::session::SessionStore;
use crate::shell::{BashBatchCmd, default_cmd_timeout, run_bash_batch_sandboxed, run_bash_sandboxed};
use crate::transcript::Transcript;
use anyhow::{Context, Result};
use async_trait::async_trait;
use serde::Deserialize;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::Mutex;

#[derive(Debug, Clone)]
pub enum SpecifierEvent {
    TurnStarted { turn: usize, meter: String },
    BashExecuted { command: String, exit_code: Option<i32>, timed_out: bool },
    SelfPruned { turn: usize, before_tokens: usize, after_tokens: usize },
    Compacted { count: usize },
    ValidationFailed { errors: Vec<String> },
    Finished { summary: String, probes_found: usize },
}

#[derive(Debug, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
enum SpecifierAction {
    Bash { command: String, #[serde(default = "default_cmd_timeout")] timeout_sec: u64 },
    BashBatch { commands: Vec<BashBatchCmd> },
    Done { summary: String },
}

/// Freehand System->Specifier session: each Orchestrator-User turn summary arrives as a user
/// message; Specifier uses Bash to inspect the repo, write/compile Rust Probes, and prune context.
pub struct SpecifierSession {
    config: MochiConfig,
    llm: Arc<dyn LlmClient>,
    transcript: Transcript,
    meter: ResourceMeter,
    context_limit: usize,
    compaction_ratio: f32,
    custom_compaction: bool,
    policy: SandboxPolicy,
    approver: Option<Arc<dyn PermissionApprover>>,
}

impl SpecifierSession {
    pub fn new(config: MochiConfig, llm: Arc<dyn LlmClient>) -> Result<Self> {
        validate_model_id(&config.specifier_model)?;
        let persona = load_persona(&config.persona_path);
        for d in [config.probes_dir(), config.project_scratchpad_dir(), config.conv_scratchpad_dir(), config.conv_assets_dir()] {
            let _ = std::fs::create_dir_all(d);
        }
        let spec_tpath = config.specifier_transcript_path();
        let sys = specifier_system_prompt(
            &persona, &config.probes_dir().display().to_string(), &spec_tpath.display().to_string(),
            &config.project_scratchpad_dir().display().to_string(), &config.conv_scratchpad_dir().display().to_string(),
            &config.conv_assets_dir().display().to_string(),
        );
        let transcript = Transcript::load_or_new(sys, Some(spec_tpath))?;
        if let Some(pid) = &config.project_id && let Some(cid) = &config.conversation_id
            && let Some(store) = SessionStore::from_project_data_dir(&config.project_data_dir)
        {
            let _ = store.register_subconversation(pid, cid, "specifier", "specifier", "subconversations/specifier.jsonl");
        }
        let init_limit = config.effective_context_budget(None);
        let mut meter = ResourceMeter::new(config.max_executor_turns, init_limit);
        meter.context_tokens = transcript.estimated_tokens();
        let policy = SandboxPolicy::from_config(&config);
        Ok(Self { config, llm, transcript, meter, context_limit: init_limit, compaction_ratio: 0.75, custom_compaction: false, policy, approver: None })
    }

    pub fn with_approver(mut self, approver: Arc<dyn PermissionApprover>) -> Self { self.approver = Some(approver); self }
    pub fn with_compaction(mut self, context_limit: usize, compaction_ratio: f32) -> Self {
        self.context_limit = context_limit.max(64); self.compaction_ratio = compaction_ratio;
        self.custom_compaction = true; self.meter.context_limit = self.context_limit; self
    }
    pub fn self_prune_count(&self) -> usize { self.transcript.self_prune_count }

    pub async fn ingest_orchestrator_turn(
        &mut self,
        turn_summary: &str,
        max_agent_turns: usize,
        on_event: &mut (dyn FnMut(SpecifierEvent) + Send),
    ) -> Result<(String, Vec<(PathBuf, ProbeSpec)>)> {
        if !self.custom_compaction
            && let Some(model_ctx) = self.llm.model_context_window(&self.config.specifier_model).await
        {
            self.context_limit = self.config.effective_context_budget(Some(model_ctx));
            self.meter.context_limit = self.context_limit;
        }
        self.meter.context_tokens = self.transcript.estimated_tokens();
        self.transcript.push(ChatMessage::user(format!("{turn_summary}\n{}", self.meter.format())))?;
        let mut compaction_demanded = false;
        let mut final_summary = String::new();
        let max_steps = max_agent_turns.max(1);
        let mut cached_probes: Option<Vec<(PathBuf, ProbeSpec)>> = None;

        for step in 1..=max_steps {
            if self.transcript.should_compact(self.context_limit, self.compaction_ratio) {
                if compaction_demanded {
                    if self.transcript.emergency_compact(self.context_limit, self.compaction_ratio)? {
                        on_event(SpecifierEvent::Compacted { count: self.transcript.compactions });
                    }
                    compaction_demanded = false;
                } else {
                    compaction_demanded = true;
                    self.meter.context_tokens = self.transcript.estimated_tokens();
                    self.transcript.push(ChatMessage::user(format!(
                        "MANDATORY COMPACTION: Prune verbose lines in `{}` via `bash` now.\n{}",
                        self.config.specifier_transcript_path().display(), self.meter.format()
                    )))?;
                }
            } else { compaction_demanded = false; }

            self.meter.turn = step;
            self.meter.context_tokens = self.transcript.estimated_tokens();
            on_event(SpecifierEvent::TurnStarted { turn: step, meter: self.meter.format() });
            let reply = self.llm.chat(&self.config.specifier_model, &self.transcript.messages, Some(4096)).await?;
            self.meter.add_cost(reply.cost_usd);
            self.transcript.push(ChatMessage::assistant(&reply.content))?;

            let action: SpecifierAction = match extract_json_value(&reply.content).and_then(|v| Ok(serde_json::from_value(v)?)) {
                Ok(a) => a,
                Err(e) => {
                    self.meter.context_tokens = self.transcript.estimated_tokens();
                    self.transcript.push(ChatMessage::user(format!("Invalid JSON action ({e}). Output bash, bash_batch, or done.\n{}", self.meter.format())))?;
                    continue;
                }
            };

            let feedback = match action {
                SpecifierAction::Bash { command, timeout_sec } => {
                    let r = run_bash_sandboxed(&self.config.workspace_dir, &command, timeout_sec, self.config.max_timeout_sec, &self.policy, self.approver.as_deref()).await?;
                    on_event(SpecifierEvent::BashExecuted { command: r.command.clone(), exit_code: r.exit_code, timed_out: r.timed_out });
                    let mut out = r.format_compact();
                    if let Ok(Some(st)) = self.transcript.sync_from_disk() {
                        compaction_demanded = false;
                        on_event(SpecifierEvent::SelfPruned { turn: step, before_tokens: st.before_tokens, after_tokens: st.after_tokens });
                        out.push_str(&format!("\n[specifier self-pruned #{}: {} -> {} tok]", st.edit_number, st.before_tokens, st.after_tokens));
                    }
                    out
                }
                SpecifierAction::BashBatch { commands } => {
                    let rs = run_bash_batch_sandboxed(&self.config.workspace_dir, &commands, self.config.max_timeout_sec, &self.policy, self.approver.clone()).await?;
                    let mut out = format!("BATCH ({} cmds)", rs.len());
                    for (i, r) in rs.into_iter().enumerate() {
                        on_event(SpecifierEvent::BashExecuted { command: r.command.clone(), exit_code: r.exit_code, timed_out: r.timed_out });
                        out.push_str(&format!("\n#{i} {}", r.format_compact()));
                    }
                    if let Ok(Some(st)) = self.transcript.sync_from_disk() {
                        compaction_demanded = false;
                        on_event(SpecifierEvent::SelfPruned { turn: step, before_tokens: st.before_tokens, after_tokens: st.after_tokens });
                        out.push_str(&format!("\n[specifier self-pruned #{}: {} -> {} tok]", st.edit_number, st.before_tokens, st.after_tokens));
                    }
                    out
                }
                SpecifierAction::Done { summary } => {
                    let existing = LivingLedger::load(self.config.ledger_path()).unwrap_or_default();
                    let (reconciled, mut errs) = LivingLedger::reconcile_from_probes_dir(&self.config.probes_dir(), &existing)?;
                    let discovered = match discover_probes_in_dir(&self.config.probes_dir(), &self.config.workspace_dir, &self.config.cache_dir.join("probe_bins")) {
                        Ok(p) => Some(p),
                        Err(e) => { errs.push(format!("probe compile/describe error: {e}")); None }
                    };
                    if errs.is_empty() { reconciled.save(self.config.ledger_path())?; cached_probes = discovered; final_summary = summary; break; }
                    on_event(SpecifierEvent::ValidationFailed { errors: errs.clone() });
                    if step == max_steps { reconciled.save(self.config.ledger_path())?; final_summary = summary; break; }
                    format!(
                        "LEDGER VALIDATION FAILED — fix these Probe metadata/build errors before calling done:\n- {}\nRequired header per block: `//! @id: <slug>`, `//! @summary: <5-300 chars>`, `//! @rationale: <3-500 chars>`, `//! @context: <3-500 chars>`, `//! @stake: <1-10>`.",
                        errs.join("\n- ")
                    )
                }
            };
            self.meter.context_tokens = self.transcript.estimated_tokens();
            self.transcript.push(ChatMessage::user(format!("{feedback}\n{}", self.meter.format())))?;
        }

        let probes = match cached_probes {
            Some(p) => p,
            None => {
                let existing = LivingLedger::load(self.config.ledger_path()).unwrap_or_default();
                let (reconciled, _) = LivingLedger::reconcile_from_probes_dir(&self.config.probes_dir(), &existing)?;
                reconciled.save(self.config.ledger_path())?;
                discover_probes_in_dir(&self.config.probes_dir(), &self.config.workspace_dir, &self.config.cache_dir.join("probe_bins"))?
            }
        };
        on_event(SpecifierEvent::Finished { summary: final_summary.clone(), probes_found: probes.len() });
        Ok((final_summary, probes))
    }
}

pub struct Specifier {
    specifier_model: String,
    llm: Arc<dyn LlmClient>,
    active_probes: Mutex<Vec<ProbeSpec>>,
}

impl Specifier {
    pub fn new(specifier_model: impl Into<String>, llm: Arc<dyn LlmClient>) -> Result<Self> {
        let model = specifier_model.into();
        validate_model_id(&model)?;
        Ok(Self { specifier_model: model, llm, active_probes: Mutex::new(Vec::new()) })
    }
    pub async fn set_probes(&self, probes: Vec<ProbeSpec>) { *self.active_probes.lock().await = probes; }
}

#[derive(Debug, Deserialize)]
#[serde(tag = "resolution", rename_all = "snake_case")]
enum SpecifierVerdictJson {
    ProbeFixed { updated_spec_code: String, explanation: String, #[serde(default)] updated_check: Option<serde_json::Value> },
    EscalateToUser { question: String, contradiction: String },
    RejectedBySpecifier { guidance: String },
}

#[async_trait]
impl SpecifierAdjudicator for Specifier {
    async fn adjudicate(&self, appeal: &Appeal) -> Result<AppealResolution> {
        validate_model_id(&self.specifier_model)?;
        let probe = self.active_probes.lock().await.iter().find(|p| p.name == appeal.probe_name).cloned().unwrap_or(ProbeSpec {
            name: appeal.probe_name.clone(), adapter_cmd: Vec::new(), resource_version: "v1".into(), requests: Vec::new(), probe_binary: None, probe_source_hash: None,
        });
        let prompt = specifier_adjudicate_prompt(appeal, &probe);
        let resp = self.llm.chat(&self.specifier_model, &[ChatMessage::user(prompt.clone())], Some(1536)).await?;
        let val = match extract_json_value(&resp.content) {
            Ok(v) => v,
            Err(_) => extract_json_value(&self.llm.chat(&self.specifier_model, &[ChatMessage::user(format!("{prompt}\nOutput ONLY valid JSON."))], Some(1536)).await?.content)?,
        };
        Ok(match serde_json::from_value::<SpecifierVerdictJson>(val).context("parse Specifier adjudication JSON")? {
            SpecifierVerdictJson::ProbeFixed { updated_spec_code, explanation, updated_check } => AppealResolution::ProbeFixed { updated_spec_code, explanation, updated_check },
            SpecifierVerdictJson::EscalateToUser { question, contradiction } => AppealResolution::EscalateToUser { question, contradiction },
            SpecifierVerdictJson::RejectedBySpecifier { guidance } => AppealResolution::RejectedBySpecifier { guidance },
        })
    }
    async fn elaborate(&self, req: &ElaborationRequest) -> Result<ElaborationResponse> {
        validate_model_id(&self.specifier_model)?;
        let prompt = format!("Clarify Probe '{}/{}' concisely:\n{}", req.probe_name, req.request_id, req.question);
        let resp = self.llm.chat(&self.specifier_model, &[ChatMessage::user(prompt)], Some(1024)).await?;
        Ok(ElaborationResponse { clarification: resp.content.trim().to_string() })
    }
}
