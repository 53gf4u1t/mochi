use crate::circuit::{Appeal, AppealResolution, ElaborationRequest, ElaborationResponse, SpecifierAdjudicator};
use crate::config::{MochiConfig, load_persona, validate_model_id};
use crate::freehand::FreehandDriver;
use crate::ledger::LivingLedger;
use crate::llm::{LlmClient, ModelResponse, ResourceMeter, ResponseItem, ResponseRequest, ToolChoice};
use crate::probe::ProbeSpec;
use crate::prompts::{extract_json_value, specifier_adjudicate_prompt, specifier_system_prompt};
use crate::rust_probe::discover_probes_in_dir;
use crate::sandbox::{PermissionApprover, SandboxPolicy};
use crate::session::SessionStore;
use crate::shell::default_cmd_timeout;
use crate::tools::{specifier_adjudicate_tools, specifier_tools};
use crate::transcript::Transcript;
use anyhow::{Context, Result};
use async_trait::async_trait;
use serde::Deserialize;
use std::path::{Path, PathBuf};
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
    Done { summary: String },
}

pub struct SpecifierSession {
    config: MochiConfig, llm: Arc<dyn LlmClient>, transcript: Transcript, meter: ResourceMeter,
    context_limit: usize, compaction_ratio: f32, custom_compaction: bool,
    policy: SandboxPolicy, approver: Option<Arc<dyn PermissionApprover>>,
}

impl SpecifierSession {
    pub fn new(config: MochiConfig, llm: Arc<dyn LlmClient>) -> Result<Self> {
        validate_model_id(&config.specifier_model)?;
        let persona = load_persona(&config.persona_path);
        for d in [config.probes_dir(), config.project_scratchpad_dir(), config.conv_scratchpad_dir(), config.conv_assets_dir()] { let _ = std::fs::create_dir_all(d); }
        let spec_tpath = config.specifier_transcript_path();
        let sys = specifier_system_prompt(
            &persona, &config.probes_dir().display().to_string(), &spec_tpath.display().to_string(),
            &config.project_scratchpad_dir().display().to_string(), &config.conv_scratchpad_dir().display().to_string(), &config.conv_assets_dir().display().to_string(),
        );
        let transcript = Transcript::load_or_new(sys, Some(spec_tpath))?;
        if let Some(pid) = &config.project_id && let Some(cid) = &config.conversation_id && let Some(store) = SessionStore::from_project_data_dir(&config.project_data_dir) {
            let _ = store.register_subconversation(pid, cid, "specifier", "specifier", "subconversations/specifier.jsonl");
        }
        let init_limit = config.effective_context_budget(None);
        let mut meter = ResourceMeter::new(config.max_specifier_turns.max(1), init_limit);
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

    fn session_id(&self) -> String {
        let pid = self.config.project_id.as_deref().unwrap_or(&self.config.project_name);
        let cid = self.config.conversation_id.as_deref().unwrap_or("default");
        format!("mochi:{pid}:{cid}:specifier")
    }

    pub async fn ingest_orchestrator_turn(
        &mut self,
        turn_summary: &str,
        on_event: &mut (dyn FnMut(SpecifierEvent) + Send),
    ) -> Result<(String, Vec<(PathBuf, ProbeSpec)>)> {
        let mut drv = FreehandDriver::new(
            &self.config.workspace_dir, self.config.max_timeout_sec, self.config.specifier_transcript_path(),
            self.context_limit, self.compaction_ratio, self.policy.clone(), self.approver.clone(), None,
        );
        drv.resolve_dynamic_context(&self.config, self.llm.as_ref(), &self.config.specifier_model, self.custom_compaction, &mut self.meter).await;
        self.context_limit = drv.context_limit;

        let max_steps = self.config.max_specifier_turns.max(1);
        self.meter.max_turns = max_steps;
        let tools = specifier_tools();
        let sid = self.session_id();
        let inv = format_probe_inventory(&self.config.probes_dir());
        self.meter.context_tokens = self.transcript.estimated_tokens();
        self.transcript.push(ResponseItem::user(format!("{turn_summary}\n{inv}\n{}", self.meter.format())))?;
        let (mut final_summary, mut cached_probes) = (String::new(), None);

        'outer: for step in 1..=max_steps {
            drv.note_turn();
            if let Some(count) = drv.check_compaction(&mut self.transcript, &mut self.meter)? { on_event(SpecifierEvent::Compacted { count }); }
            self.meter.turn = step; self.meter.context_tokens = self.transcript.estimated_tokens();
            on_event(SpecifierEvent::TurnStarted { turn: step, meter: self.meter.format() });
            let reply = self.llm.respond(
                ResponseRequest::new(&self.config.specifier_model, self.transcript.input_items()).with_instructions(self.transcript.instructions())
                    .with_tools(&tools, ToolChoice::Required).with_max_output_tokens(4096).with_session_id(&sid),
            ).await?;
            self.meter.add_cost(reply.cost_usd); self.meter.add_cached_tokens(reply.cached_tokens);

            let (out_items, calls) = normalize_specifier_calls(&reply, step);
            self.transcript.extend(out_items)?;
            if calls.is_empty() {
                self.meter.context_tokens = self.transcript.estimated_tokens();
                self.transcript.push(ResponseItem::user(format!("Call `bash` or `done`.\n{}", self.meter.format())))?;
                continue;
            }

            let mut idx = 0usize;
            while idx < calls.len() {
                let (mut bash_ids, mut bash_cmds) = (Vec::new(), Vec::new());
                while idx < calls.len() && calls[idx].1 == "bash" {
                    match decode_specifier_action(&calls[idx].1, &calls[idx].2) {
                        Ok(SpecifierAction::Bash { command, timeout_sec }) => { bash_ids.push(calls[idx].0.clone()); bash_cmds.push((command, timeout_sec)); }
                        Err(e) => { self.meter.context_tokens = self.transcript.estimated_tokens(); self.transcript.push(ResponseItem::function_call_output(&calls[idx].0, format!("Invalid tool args ({e}).\n{}", self.meter.format())))?; }
                        _ => {}
                    }
                    idx += 1;
                }
                if !bash_cmds.is_empty() {
                    let (pairs, pruned) = drv.exec_bash_parallel(&mut self.transcript, &bash_cmds).await?;
                    if let Some(st) = pruned { on_event(SpecifierEvent::SelfPruned { turn: step, before_tokens: st.before_tokens, after_tokens: st.after_tokens }); }
                    for (cid, (r, out)) in bash_ids.into_iter().zip(pairs) {
                        on_event(SpecifierEvent::BashExecuted { command: r.command, exit_code: r.exit_code, timed_out: r.timed_out });
                        self.meter.context_tokens = self.transcript.estimated_tokens();
                        self.transcript.push(ResponseItem::function_call_output(&cid, format!("{out}\n{}", drv.format_meter_with_prune_advice(&self.transcript, &self.meter))))?;
                    }
                    continue;
                }

                let (call_id, name, args) = &calls[idx];
                idx += 1;
                let action = match decode_specifier_action(name, args) {
                    Ok(a) => a,
                    Err(e) => { self.meter.context_tokens = self.transcript.estimated_tokens(); self.transcript.push(ResponseItem::function_call_output(call_id, format!("Invalid tool args ({e}).\n{}", self.meter.format())))?; continue; }
                };
                if let SpecifierAction::Done { summary } = action {
                    let existing = LivingLedger::load(self.config.ledger_path()).unwrap_or_default();
                    let (reconciled, mut errs) = LivingLedger::reconcile_from_probes_dir(&self.config.probes_dir(), &existing)?;
                    let discovered = match discover_probes_in_dir(&self.config.probes_dir(), &self.config.workspace_dir, &self.config.cache_dir.join("probe_bins")) {
                        Ok(p) => Some(p),
                        Err(e) => { errs.push(format!("probe compile/describe error: {e}")); None }
                    };
                    let (feedback, finished) = if errs.is_empty() {
                        reconciled.save(self.config.ledger_path())?; cached_probes = discovered; final_summary = summary;
                        ("OK: Probes compiled and LivingLedger validated.".into(), true)
                    } else {
                        on_event(SpecifierEvent::ValidationFailed { errors: errs.clone() });
                        if step == max_steps { reconciled.save(self.config.ledger_path())?; final_summary = summary; ("Max steps reached.".into(), true) }
                        else { (format!("LEDGER VALIDATION FAILED — fix these Probe metadata/build errors before calling done:\n- {}\nRequired header per block: `//! @id: <slug>`, `//! @summary: <5-1000 chars>`, `//! @rationale: <3-1000 chars>`, `//! @context: <3-1000 chars>`, `//! @stake: <1-10>`.", errs.join("\n- ")), false) }
                    };
                    self.meter.context_tokens = self.transcript.estimated_tokens();
                    self.transcript.push(ResponseItem::function_call_output(call_id, format!("{feedback}\n{}", self.meter.format())))?;
                    if finished { break 'outer; }
                }
            }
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

fn format_probe_inventory(probes_dir: &Path) -> String {
    let Ok((ledger, _)) = LivingLedger::reconcile_from_probes_dir(probes_dir, &LivingLedger::new()) else { return "[Existing Probes: none]".into(); };
    if ledger.requirements.is_empty() { return "[Existing Probes: none]".into(); }
    let mut lines = vec!["[Existing Probes]".to_string()];
    for r in &ledger.requirements {
        let (sum, ctx): (String, String) = (r.summary.chars().take(90).collect(), r.context.chars().take(60).collect());
        lines.push(format!("- probes/{}.rs | @id: {} (stake={}) | {sum} [{ctx}]", r.probe_name.as_deref().unwrap_or("probe"), r.id, r.stake));
    }
    lines.join("\n")
}
fn normalize_specifier_calls(reply: &ModelResponse, step: usize) -> (Vec<ResponseItem>, Vec<(String, String, String)>) {
    let calls: Vec<_> = reply.function_calls().into_iter().map(|(c, n, a)| (c.to_string(), n.to_string(), a.to_string())).collect();
    if !calls.is_empty() { return (reply.output.clone(), calls); }
    let text = reply.output_text();
    if let Ok(val) = extract_json_value(&text) && let Some(act) = val.get("action").and_then(|v| v.as_str()) {
        let (cid, args) = (format!("spec_{step}"), val.to_string());
        return (vec![ResponseItem::function_call(&cid, act, &args)], vec![(cid, act.to_string(), args)]);
    }
    (reply.output.clone(), Vec::new())
}
fn decode_specifier_action(name: &str, args: &str) -> Result<SpecifierAction> {
    let mut val = extract_json_value(args)?;
    if let Some(obj) = val.as_object_mut() { obj.entry("action").or_insert_with(|| serde_json::Value::String(name.to_string())); }
    Ok(serde_json::from_value(val)?)
}

pub struct Specifier { specifier_model: String, llm: Arc<dyn LlmClient>, active_probes: Mutex<Vec<ProbeSpec>> }

impl Specifier {
    pub fn new(specifier_model: impl Into<String>, llm: Arc<dyn LlmClient>) -> Result<Self> {
        let model = specifier_model.into(); validate_model_id(&model)?;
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
        let tools = specifier_adjudicate_tools();
        let input = [ResponseItem::user(specifier_adjudicate_prompt(appeal, &probe))];
        let resp = self.llm.respond(ResponseRequest::new(&self.specifier_model, &input).with_tools(&tools, ToolChoice::Named("adjudicate_appeal".into())).with_max_output_tokens(1536)).await?;
        let text = resp.output_text();
        let raw = resp.function_calls().first().map(|(_, _, a)| *a).unwrap_or(&text);
        let val = extract_json_value(raw).context("extract Specifier adjudication JSON")?;
        Ok(match serde_json::from_value::<SpecifierVerdictJson>(val).context("parse Specifier adjudication JSON")? {
            SpecifierVerdictJson::ProbeFixed { updated_spec_code, explanation, updated_check } => AppealResolution::ProbeFixed { updated_spec_code, explanation, updated_check },
            SpecifierVerdictJson::EscalateToUser { question, contradiction } => AppealResolution::EscalateToUser { question, contradiction },
            SpecifierVerdictJson::RejectedBySpecifier { guidance } => AppealResolution::RejectedBySpecifier { guidance },
        })
    }
    async fn elaborate(&self, req: &ElaborationRequest) -> Result<ElaborationResponse> {
        validate_model_id(&self.specifier_model)?;
        let input = [ResponseItem::user(format!("Clarify Probe '{}/{}' concisely:\n{}", req.probe_name, req.request_id, req.question))];
        let resp = self.llm.respond(ResponseRequest::new(&self.specifier_model, &input).with_max_output_tokens(1024)).await?;
        Ok(ElaborationResponse { clarification: resp.output_text().trim().to_string() })
    }
}
