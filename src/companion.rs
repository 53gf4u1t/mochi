use crate::{
    clone::CloneBackend,
    clone_data::{format_question_with_options, record_qa_turn_with_media},
    config::{MochiConfig, UserSettings, load_persona, validate_model_id},
    embedder::Embedder,
    ext_router::AgentRole,
    ext_runtime::AgentExtensions,
    fast_path::{FastPathOutcome, FastPathSession},
    freehand::{FreehandDriver, apply_guarded_mark_prunable, normalize_tool_calls},
    ledger::LivingLedger,
    llm::{
        ItemMeta, LlmClient, MessageRole, ModelResponse, ResourceMeter, ResponseItem,
        ResponseRequest, ToolChoice, TranscriptRecord, now_unix_ms, stamp_message_with_meta,
    },
    media::{ingest_image_ref, resolve_media_to_base64},
    probe::SubjectiveEvaluator,
    probe_hub::{
        LoadedProbes, PlanEvent, ProbeHub, ProbePlanItem, ProbeReadyWaiter,
        snapshot_probes_compact, validate_probes_dir,
    },
    prompts::{companion_system_prompt, extract_json_value, strip_think_tags},
    protocol::DelegationPacket,
    rag::RagStore,
    research::{FACT_TOOL_PREFIX, ProjectFactAgent},
    rust_probe::{discover_probes_in_dir, readonly_adapter_paths_in},
    sandbox::{PermissionApprover, SandboxPolicy},
    scheduler::{ScheduleManager, ScheduleNotification, is_schedule_tool},
    shell::default_cmd_timeout,
    system_log::{self, SystemEventKind},
    tool_guard::{
        AgentReceipt, GuardAgent, GuardContext, UserIntentTracker, guard_ask_project_fact,
        guard_ask_question, guard_commit_probe_plan, guard_dispatch_direct_executor,
        guard_manage_extension, guard_review_direct_failures, guard_schedule,
    },
    tools::companion_tools,
    transcript::Transcript,
    web_research::{
        WebResearchManager, WebToolkit, handle_web_research_call_guarded, is_web_research_tool,
        sleep_until_next_result,
    },
};
use anyhow::{Context, Result, anyhow};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::{BTreeMap, HashSet},
    fs,
    path::{Path, PathBuf},
    sync::Arc,
};

const MAX_PROBE_AUTHOR_RETRIES: usize = 3;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClarifyingQuestion {
    pub question: String,
    pub options: Vec<String>,
    pub multi_select: bool,
    pub note_prompt: String,
    pub clone_prediction: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UserAnswer {
    pub selected: Vec<String>,
    pub custom: Option<String>,
    pub note: Option<String>,
}

impl UserAnswer {
    pub fn from_choice(choice: impl Into<String>, note: Option<String>) -> Self {
        Self {
            selected: vec![choice.into()],
            custom: None,
            note: note.filter(|n| !n.trim().is_empty()),
        }
    }
    pub fn formatted_response(&self) -> String {
        let mut parts = self.selected.clone();
        if let Some(c) = &self.custom
            && !c.trim().is_empty()
        {
            parts.push(c.trim().to_string());
        }
        if parts.is_empty() {
            "(no selection)".to_string()
        } else {
            parts.join("; ")
        }
    }
    pub fn thinking_text<'a>(&'a self, fallback: &'a str) -> &'a str {
        self.note
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(fallback)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnSummary {
    pub turn_no: usize,
    pub question: String,
    pub response: String,
    pub note: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub media_paths: Vec<String>,
}

#[derive(Debug, Serialize, Deserialize)]
struct AskQuestionArgs {
    question: String,
    #[serde(default)]
    options: Vec<String>,
    #[serde(default)]
    multi_select: bool,
    #[serde(default = "default_note_prompt")]
    note_prompt: String,
}

fn default_note_prompt() -> String {
    "Why does that feel better to you? (optional reasoning for <think>)".into()
}

#[derive(Debug, Clone)]
pub struct PlanCommitOutcome {
    pub summary: String,
    pub probes: LoadedProbes,
}

/// Async dispatch payload handed to TUI background runner when Companion commits a plan
/// non-blockingly so Chat stays responsive while Specifier-Exploiter loops compile Probes.
pub struct DispatchedPlan {
    pub summary: String,
    pub probe_names: Vec<String>,
    pub waiters: Vec<ProbeReadyWaiter>,
    pub hub: Arc<ProbeHub>,
}

pub type PlanDispatchCallback = Arc<dyn Fn(DispatchedPlan) + Send + Sync>;

#[derive(Debug, Clone, Default)]
pub struct CompanionTurnOutcome {
    pub reply: Option<String>,
    pub question: Option<ClarifyingQuestion>,
    pub plan_committed: Option<PlanCommitOutcome>,
    pub fast_path_summary: Option<String>,
    pub dispatched_plan_summary: Option<String>,
}

pub const CLONE_TOOL_PREFIX: &str = "[AskQuestion#";
pub const USER_ANSWER_PREFIX: &str = "[AskQuestion -> User answer]: ";
pub const PLAN_TOOL_PREFIX: &str = "[ProbePlan]";
pub const SKIPPED_QUESTION_PREFIX: &str = "[User sent a new ";
pub const PENDING_WIRE_NOTE: &str = "[pending]";

#[derive(Debug, Deserialize)]
struct CommitProbePlanArgs {
    #[serde(alias = "probes")]
    upsert_probes: Vec<ProbePlanItem>,
    #[serde(default)]
    remove_probes: Vec<String>,
    summary: String,
}

#[derive(Debug, Deserialize)]
struct DispatchDirectArgs {
    summary: String,
    #[serde(flatten)]
    packet: DelegationPacket,
}

#[derive(Debug, Deserialize)]
struct ReviewDirectArgs {
    #[serde(default)]
    accept_update_probes: Vec<ProbePlanItem>,
    #[serde(default)]
    reject_feedback: String,
    #[serde(default)]
    abort_to_full_spec: bool,
}

/// Returns the still-unanswered `ask_question` call_id (if any) from `history`.
pub(crate) fn find_pending_ask_call_id(history: &[ResponseItem]) -> Option<String> {
    let mut pending: Option<String> = None;
    for (i, item) in history.iter().enumerate() {
        match item {
            ResponseItem::FunctionCall { call_id, name, .. } if name == "ask_question" => {
                let is_clone_beat = history.get(i + 1).is_some_and(|n| {
                    matches!(n, ResponseItem::FunctionCallOutput { output, .. } if output.starts_with(CLONE_TOOL_PREFIX))
                });
                if !is_clone_beat {
                    pending = Some(call_id.clone());
                }
            }
            ResponseItem::FunctionCallOutput { call_id, output }
                if output.starts_with(USER_ANSWER_PREFIX)
                    && pending.as_deref() == Some(call_id.as_str()) =>
            {
                pending = None;
            }
            ResponseItem::Message {
                role: MessageRole::User,
                content,
            } if content.starts_with(USER_ANSWER_PREFIX) => {
                pending = None;
            }
            _ => {}
        }
    }
    pending
}

/// Wraps a streaming text-delta callback so `<think>...</think>` blocks never leak to the UI.
fn wrap_think_stripping_delta(
    cb: crate::llm::TextDeltaCallback,
) -> crate::llm::TextDeltaCallback {
    let state = std::sync::Mutex::new((false, String::new()));
    Arc::new(move |chunk: &str| {
        let Ok(mut guard) = state.lock() else {
            return;
        };
        let (in_think, pending) = &mut *guard;
        pending.push_str(chunk);
        loop {
            if *in_think {
                if let Some(end) = pending.find("</think>") {
                    pending.drain(..end + "</think>".len());
                    *in_think = false;
                } else {
                    let keep = pending.len().min("</think>".len());
                    let drain_to = pending.len() - keep;
                    if drain_to > 0 && pending.is_char_boundary(drain_to) {
                        pending.drain(..drain_to);
                    }
                    break;
                }
            } else if let Some(start) = pending.find("<think>") {
                let visible: String = pending.drain(..start).collect();
                if !visible.is_empty() {
                    cb(&visible);
                }
                pending.drain(..("<think>".len()));
                *in_think = true;
            } else if pending.len() > "<think>".len() {
                let mut cut = pending.len() - "<think>".len();
                while cut > 0 && !pending.is_char_boundary(cut) {
                    cut -= 1;
                }
                if cut > 0 {
                    let visible: String = pending.drain(..cut).collect();
                    cb(&visible);
                }
                break;
            } else {
                break;
            }
        }
    })
}

/// Unified Mochi Companion: aligns with the user + User Clone, answers codebase questions via
/// persistent `ProjectFactAgent`, owns the living Probe plan (`commit_probe_plan` -> `ProbeHub`
/// Specifier-Exploiter loops and `dispatch_direct_executor` Fast Path), and has strictly offline
/// read-only workspace + RW scratchpads/assets `bash` solely for reading its full transcript and
/// inspecting mandatory user inputs.
pub struct Companion {
    config: MochiConfig,
    llm: Arc<dyn LlmClient>,
    clone: Option<Arc<dyn CloneBackend>>,
    persona: String,
    transcript: Transcript,
    meter: ResourceMeter,
    context_limit: usize,
    compaction_ratio: f32,
    custom_compaction: bool,
    policy: SandboxPolicy,
    approver: Option<Arc<dyn PermissionApprover>>,
    evaluator: Option<Arc<dyn SubjectiveEvaluator>>,
    turns_summarized: usize,
    ask_call_index: usize,
    pending_call_id: Option<String>,
    fact_agent: Option<ProjectFactAgent>,
    web: WebResearchManager,
    sched: ScheduleManager,
    ext: AgentExtensions,
    active_hub: Arc<ProbeHub>,
    fast_path_done: Option<String>,
    last_probe_snapshot: Option<BTreeMap<String, String>>,
    ingested_attachments: HashSet<PathBuf>,
    intent_tracker: UserIntentTracker,
    human_turns: Vec<String>,
    receipt: AgentReceipt,
    recent_guard_rejections: Vec<String>,
    headless: bool,
}

impl Companion {
    pub fn new(
        config: MochiConfig,
        llm: Arc<dyn LlmClient>,
        clone: Option<Arc<dyn CloneBackend>>,
    ) -> Self {
        let sched = ScheduleManager::new(
            config.resolved_data_dir(),
            "companion",
            config.conversation_id.clone(),
            Some(config.workspace_dir.display().to_string()),
            true,
        );
        let persona = load_persona(&config.persona_path);
        for d in [
            config.probes_dir(),
            config.project_scratchpad_dir(),
            config.conv_scratchpad_dir(),
            config.conv_assets_dir(),
        ] {
            let _ = fs::create_dir_all(d);
        }
        let tpath = config.companion_transcript_path();
        let full_log = Transcript::full_log_path_for(&tpath);
        let full_log_str = full_log.to_string_lossy().into_owned();
        let sys = build_companion_sys(&config, &persona, false, Some(&full_log_str));
        let transcript = Transcript::load_or_new(sys.clone(), Some(tpath))
            .unwrap_or_else(|_| Transcript::new(sys, None).expect("in-memory transcript"));
        let init_limit = config.effective_context_budget(None);
        let mut meter = ResourceMeter::new(config.max_specifier_turns, init_limit);
        meter.context_tokens = transcript.estimated_tokens();

        // Kernel-enforced boundary: read-only workspace + RW scratchpads/assets + strictly offline.
        let mut policy = SandboxPolicy::from_config(&config)
            .with_workspace_readonly(true)
            .with_scratchpad_only_writes(true)
            .with_extensions_from_config(&config, false);
        policy.set_allow_network(false);
        if let Some(full) = transcript.full_log_path() {
            policy = policy.with_extra_readonly_paths([full.to_path_buf()]);
        }

        let tk = WebToolkit::new(
            UserSettings::data_dir(),
            config.web_search_port,
            config.web_search_url.clone(),
        );
        let web = WebResearchManager::new(
            Arc::clone(&llm),
            config.research_model.clone(),
            tk,
            Some(config.research_dir()),
        )
        .with_config(config.clone())
        .with_session_prefix(config.session_id("web_research", "companion"))
        .with_max_steps(config.max_specifier_turns);
        let ext = AgentExtensions::load_for_config(&config, AgentRole::Companion);
        let intent_tracker = UserIntentTracker::load_or_new(&config.conversation_dir);
        let human_turns: Vec<String> = transcript
            .items
            .iter()
            .filter_map(|it| match it {
                ResponseItem::Message { role: MessageRole::User, content }
                    if !content.starts_with("[WebResearch ") && !content.starts_with("[Schedule ") =>
                {
                    Some(content.clone())
                }
                ResponseItem::FunctionCallOutput { output, .. } if output.starts_with(USER_ANSWER_PREFIX) => {
                    Some(output.clone())
                }
                _ => None,
            })
            .collect();

        let turns_summarized = transcript
            .items
            .iter()
            .filter(|m| matches!(m, ResponseItem::FunctionCallOutput { output, .. } if output.starts_with(USER_ANSWER_PREFIX)))
            .count();
        let mut ask_call_index = transcript
            .items
            .iter()
            .filter(|m| matches!(m, ResponseItem::FunctionCall { name, .. } if name == "ask_question"))
            .count();
        if !ask_call_index.is_multiple_of(2) {
            ask_call_index += 1;
        }
        let pending_call_id = find_pending_ask_call_id(&transcript.items);

        Self {
            config,
            llm,
            clone,
            persona,
            transcript,
            meter,
            context_limit: init_limit,
            compaction_ratio: 0.75,
            custom_compaction: false,
            policy,
            approver: None,
            evaluator: None,
            turns_summarized,
            ask_call_index,
            pending_call_id,
            fact_agent: None,
            web,
            sched,
            ext,
            active_hub: ProbeHub::new(),
            fast_path_done: None,
            last_probe_snapshot: None,
            ingested_attachments: HashSet::new(),
            intent_tracker,
            human_turns,
            receipt: AgentReceipt::default(),
            recent_guard_rejections: Vec::new(),
            headless: false,
        }
    }

    pub fn with_headless(mut self, headless: bool) -> Self {
        self.headless = headless;
        let full_str = self
            .transcript
            .full_log_path()
            .map(|p| p.to_string_lossy().into_owned());
        let sys = build_companion_sys(&self.config, &self.persona, headless, full_str.as_deref());
        if let Some(ResponseItem::Message {
            role: MessageRole::Developer,
            content,
        }) = self.transcript.items.first_mut()
        {
            *content = sys;
        }
        self
    }

    pub fn with_approver(mut self, approver: Arc<dyn PermissionApprover>) -> Self {
        self.approver = Some(approver);
        self
    }

    pub fn with_evaluator(mut self, evaluator: Arc<dyn SubjectiveEvaluator>) -> Self {
        self.evaluator = Some(evaluator);
        self
    }

    pub fn with_compaction(mut self, context_limit: usize, compaction_ratio: f32) -> Self {
        self.context_limit = context_limit.max(64);
        self.compaction_ratio = compaction_ratio;
        self.custom_compaction = true;
        self.meter.context_limit = self.context_limit;
        self.meter.compaction_ratio = compaction_ratio;
        self
    }

    pub fn take_fired_schedules(&mut self) -> Vec<ScheduleNotification> {
        self.sched.drain_fired()
    }
    pub fn history(&self) -> &[ResponseItem] {
        // Expose non-developer items to preserve compatibility with chat display & tests.
        if matches!(
            self.transcript.items.first(),
            Some(ResponseItem::Message {
                role: MessageRole::Developer,
                ..
            })
        ) {
            &self.transcript.items[1..]
        } else {
            &self.transcript.items
        }
    }
    pub fn metas(&self) -> &[Option<ItemMeta>] {
        if matches!(
            self.transcript.items.first(),
            Some(ResponseItem::Message {
                role: MessageRole::Developer,
                ..
            })
        ) && self.transcript.metas.len() > 1
        {
            &self.transcript.metas[1..]
        } else {
            &self.transcript.metas
        }
    }
    pub fn ask_call_index(&self) -> usize {
        self.ask_call_index
    }
    pub fn self_prune_count(&self) -> usize {
        self.transcript.self_prune_count
    }
    pub fn probe_hub(&self) -> Arc<ProbeHub> {
        Arc::clone(&self.active_hub)
    }
    pub fn take_probe_hub(&mut self) -> Option<Arc<ProbeHub>> {
        self.active_hub.has_workers().then(|| Arc::clone(&self.active_hub))
    }
    pub fn take_fast_path_summary(&mut self) -> Option<String> {
        self.fast_path_done.take()
    }
    pub fn has_active_requirement(&self) -> bool {
        self.transcript.items.iter().any(|it| {
            matches!(
                it,
                ResponseItem::FunctionCall { name, .. }
                    if matches!(name.as_str(), "commit_probe_plan" | "dispatch_direct_executor")
            )
        }) || LivingLedger::load(self.config.ledger_path())
            .is_ok_and(|l| !l.requirements.is_empty())
    }
    pub fn save_history(&mut self) -> Result<()> {
        self.transcript.flush_to_disk()
    }
    fn session_id(&self) -> String {
        self.config.session_id("companion", "main")
    }
    fn active_model(&self) -> &str {
        if self.headless {
            &self.config.specifier_model
        } else {
            &self.config.companion_model
        }
    }

    /// Computes a compact delta of existing Probes since the previous turn so Companion stays
    /// accurately synced without re-sending the entire LivingLedger on every message.
    fn format_probe_inventory_delta(&mut self) -> String {
        let current = snapshot_probes_compact(&self.config.probes_dir(), &self.config.ledger_path());
        match &self.last_probe_snapshot {
            None => {
                self.last_probe_snapshot = Some(current.clone());
                if current.is_empty() {
                    "[Existing Probes: none]".into()
                } else {
                    let lines: Vec<String> = current
                        .iter()
                        .map(|(name, desc)| format!("- {name}.rs: {desc}"))
                        .collect();
                    format!("[Existing Probes ({}):\n{}]", current.len(), lines.join("\n"))
                }
            }
            Some(prev) => {
                let mut changes = Vec::new();
                for (name, desc) in &current {
                    match prev.get(name) {
                        None => changes.push(format!("+ {name}.rs: {desc}")),
                        Some(old) if old != desc => changes.push(format!("~ {name}.rs: {desc}")),
                        _ => {}
                    }
                }
                for name in prev.keys() {
                    if !current.contains_key(name) {
                        changes.push(format!("- {name}.rs (removed)"));
                    }
                }
                self.last_probe_snapshot = Some(current);
                if changes.is_empty() {
                    String::new()
                } else {
                    format!("[Probe changes since last turn:\n{}]", changes.join("\n"))
                }
            }
        }
    }

    fn persist_pending_note_if_unclosed(&mut self) {
        let Some(cid) = self.pending_call_id.clone() else {
            return;
        };
        let has_output = self.transcript.items.iter().any(|it| {
            matches!(it, ResponseItem::FunctionCallOutput { call_id, .. } if call_id == &cid)
        });
        if !has_output {
            let _ = self
                .transcript
                .push(ResponseItem::function_call_output(cid, PENDING_WIRE_NOTE));
        }
    }

    fn list_attachment_paths(&self) -> Vec<String> {
        let mut attached: Vec<String> = fs::read_dir(self.config.conversation_dir.join("attachments"))
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_file())
            .map(|p| p.display().to_string())
            .collect();
        attached.sort();
        attached
    }

    fn format_attachments_note(&self) -> String {
        let attached = self.list_attachment_paths();
        if attached.is_empty() {
            String::new()
        } else {
            format!("\n[Attached files on disk: {}]", attached.join(", "))
        }
    }

    async fn build_guard_ctx(&mut self, latest_user_msg: &str) -> GuardContext {
        let attachments = self.list_attachment_paths();
        let intent_toml = self
            .intent_tracker
            .sync(&self.config, self.llm.as_ref(), &self.human_turns, &attachments)
            .await
            .to_toml_string()
            .unwrap_or_default();
        let probes: Vec<String> = snapshot_probes_compact(&self.config.probes_dir(), &self.config.ledger_path())
            .into_iter()
            .map(|(k, v)| format!("{k}: {v}"))
            .collect();
        GuardContext {
            agent: GuardAgent::Companion.as_str().into(),
            contract_toml: intent_toml,
            latest_user_message: latest_user_msg.trim().to_string(),
            active_probes: probes,
            available_attachments: attachments,
            full_transcript_path: self
                .transcript
                .full_log_path()
                .map(|p| p.display().to_string())
                .unwrap_or_default(),
            recent_guard_rejections: self.recent_guard_rejections.clone(),
            receipt: Some(self.receipt.clone()),
            ..Default::default()
        }
    }

    fn note_guard_rejection(&mut self, tool: &str, modes: &[String]) {
        if self.recent_guard_rejections.len() >= 4 {
            self.recent_guard_rejections.remove(0);
        }
        self.recent_guard_rejections.push(format!("{tool}: {}", modes.join(",")));
    }

    async fn prepare_runtime<'a>(
        &mut self,
        ws: &'a Path,
    ) -> (String, Vec<crate::openai_types::ToolDefinition>, FreehandDriver<'a>) {
        self.policy.readonly_paths = readonly_adapter_paths_in(Some(&self.config.adapters_dir()), ws);
        let mut drv = FreehandDriver::new(
            ws,
            self.config.max_timeout_sec,
            self.context_limit,
            self.compaction_ratio,
            self.policy.clone(),
            self.approver.clone(),
            None,
        );
        let model = self.active_model().to_string();
        drv.resolve_dynamic_context(
            &self.config,
            self.llm.as_ref(),
            &model,
            self.custom_compaction,
            &mut self.meter,
        )
        .await;
        self.context_limit = drv.context_limit;
        let instructions = self
            .ext
            .augment_for_bash(self.transcript.instructions().to_string())
            .await;
        let tools = companion_tools(self.headless, self.config.web_research_enabled);
        (instructions, tools, drv)
    }

    /// Headless autonomous planning (`mochi run --auto-spec --task ...`): partitions requirements
    /// directly via `commit_probe_plan` (or `dispatch_direct_executor` Fast Path), awaits initial
    /// per-Probe Specifier compilation, and returns `(summary, probes)`.
    pub async fn run_headless_plan<F>(&mut self, task: &str, mut on_event: F) -> Result<(String, LoadedProbes)>
    where
        F: FnMut(PlanEvent) + Send,
    {
        self.headless = true;
        let full_str = self
            .transcript
            .full_log_path()
            .map(|p| p.to_string_lossy().into_owned());
        let sys = build_companion_sys(&self.config, &self.persona, true, full_str.as_deref());
        if let Some(ResponseItem::Message {
            role: MessageRole::Developer,
            content,
        }) = self.transcript.items.first_mut()
        {
            *content = sys;
        }
        let outcome = self
            .drive_turn(task, now_unix_ms(), None, None, &mut on_event)
            .await?;
        if let Some(plan) = outcome.plan_committed {
            return Ok((plan.summary, plan.probes));
        }
        let pdir = self.config.probes_dir();
        LivingLedger::update_locked(&self.config.ledger_path(), |prev| {
            Ok(LivingLedger::reconcile_from_probes_dir(&pdir, &prev)?.0)
        })?;
        let (pdir2, wdir2, cdir2) = (
            self.config.probes_dir(),
            self.config.workspace_dir.clone(),
            self.config.cache_dir.join("probe_bins"),
        );
        let probes = tokio::task::spawn_blocking(move || discover_probes_in_dir(&pdir2, &wdir2, &cdir2))
            .await
            .context("discover probes panicked")??;
        let summary = outcome
            .fast_path_summary
            .or(outcome.reply)
            .unwrap_or_else(|| "Probe plan complete.".into());
        on_event(PlanEvent::Finished {
            summary: summary.clone(),
            probes_found: probes.len(),
        });
        Ok((summary, probes))
    }

    /// Routes an interactive user message cleanly:
    /// - Casual chat -> plain text reply.
    /// - Codebase/progress/data questions -> `ask_project_fact` -> plain text reply.
    /// - Requirements/fixes/steering -> `commit_probe_plan` or `dispatch_direct_executor`
    ///   (non-blocking via `on_plan` in TUI, or awaiting v1 compilation when `on_plan` is `None`),
    ///   then brief reply or `ask_question`.
    pub async fn handle_user_message(
        &mut self,
        user_message: &str,
        on_delta: Option<crate::llm::TextDeltaCallback>,
        on_plan: Option<PlanDispatchCallback>,
    ) -> Result<CompanionTurnOutcome> {
        self.handle_user_message_at(user_message, now_unix_ms(), on_delta, on_plan)
            .await
    }

    pub async fn handle_user_message_at(
        &mut self,
        user_message: &str,
        sent_ms: u64,
        on_delta: Option<crate::llm::TextDeltaCallback>,
        on_plan: Option<PlanDispatchCallback>,
    ) -> Result<CompanionTurnOutcome> {
        let mut noop = |_: PlanEvent| {};
        self.drive_turn(user_message, sent_ms, on_delta, on_plan, &mut noop)
            .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn drive_turn(
        &mut self,
        user_message: &str,
        sent_ms: u64,
        on_delta: Option<crate::llm::TextDeltaCallback>,
        on_plan: Option<PlanDispatchCallback>,
        on_event: &mut (dyn FnMut(PlanEvent) + Send),
    ) -> Result<CompanionTurnOutcome> {
        let model = self.active_model().to_string();
        validate_model_id(&model)?;
        self.persist_pending_note_if_unclosed();
        let _ = self.sched.notify_event("user");
        for fired in self.sched.drain_fired() {
            self.transcript
                .push_user_stamped(&fired.format_message(), "schedule", now_unix_ms())?;
        }

        let probe_delta = self.format_probe_inventory_delta();
        let ext_hints = if self.transcript.items.len() <= 2 {
            let h = self.ext.task_hints(user_message);
            if h.is_empty() { String::new() } else { format!("\n{h}") }
        } else {
            String::new()
        };
        let attach_note = self.format_attachments_note();
        let delta_block = if probe_delta.is_empty() {
            String::new()
        } else {
            format!("\n{probe_delta}")
        };
        if !user_message.trim().is_empty() {
            self.human_turns.push(user_message.trim().to_string());
        }
        system_log::emit(
            self.config.project_id.as_deref(),
            self.config.conversation_id.as_deref(),
            SystemEventKind::UserMessage {
                channel: if self.headless { "headless" } else { "chat" }.into(),
                chars: user_message.len(),
                attachments: self.list_attachment_paths().len(),
            },
        );
        self.meter.context_tokens = self.transcript.estimated_tokens();
        let user_body = format!(
            "{user_message}{attach_note}{delta_block}{ext_hints}\n{}",
            self.meter.format()
        );
        self.transcript.push_user_stamped(&user_body, "user", sent_ms)?;

        let sid = self.session_id();
        let ws_dir = self.config.workspace_dir.clone();
        let (instructions, tools, drv) = self.prepare_runtime(&ws_dir).await;
        let max_steps = crate::config::effective_step_limit(self.config.max_specifier_turns);
        let mut fast_sess: Option<FastPathSession> = None;
        let mut author_failures = 0usize;
        let mut outcome = CompanionTurnOutcome::default();

        for step in 1..=max_steps {
            for n in self.web.drain_completed() {
                let _ = self.sched.notify_event("web_research");
                let wr_body = format!(
                    "[WebResearch {} {}]:\n{}",
                    n.research_id,
                    if n.ok { "done" } else { "error" },
                    n.report
                );
                self.transcript
                    .push_user_stamped(&wr_body, "web_research", now_unix_ms())?;
            }
            for fired in self.sched.drain_fired() {
                self.transcript
                    .push_user_stamped(&fired.format_message(), "schedule", now_unix_ms())?;
            }

            self.meter.turn = step;
            let (pruned, compacted) =
                drv.maybe_gc_or_compact(&mut self.transcript, &self.meter, self.llm.as_ref())?;
            if let Some(p) = pruned {
                on_event(PlanEvent::SelfPruned {
                    turn: step,
                    before_tokens: p.before_tokens,
                    after_tokens: p.after_tokens,
                });
            }
            if let Some(c) = compacted {
                on_event(PlanEvent::Compacted { count: c });
            }
            self.meter.context_tokens = self.transcript.estimated_tokens();
            on_event(PlanEvent::TurnStarted {
                turn: step,
                meter: self.meter.format(),
            });

            let input = self.build_input_window(&instructions, self.context_limit);
            let choice = if self.headless && self.web.active_count() == 0 {
                ToolChoice::Required
            } else {
                ToolChoice::Auto
            };
            let mut req = ResponseRequest::new(&model, &input)
                .with_instructions(&instructions)
                .with_tools(&tools, choice)
                .with_session_id(&sid);
            if let Some(cb) = &on_delta {
                req = req.with_on_text_delta(wrap_think_stripping_delta(Arc::clone(cb)));
            }
            let resp = self.llm.respond(req).await?;
            self.meter.add_cost(resp.cost_usd);
            self.meter.add_cached_tokens(resp.cached_tokens);
            let eff_model = resp.effective_model(&model);
            let (out_items, calls) = normalize_tool_calls(&resp, "comp", step);

            if calls.is_empty() {
                if self.web.active_count() > 0
                    && let Some(n) = sleep_until_next_result(&mut self.web).await
                {
                    let _ = self.sched.notify_event("web_research");
                    let wr_body = format!(
                        "[WebResearch {} {}]:\n{}",
                        n.research_id,
                        if n.ok { "done" } else { "error" },
                        n.report
                    );
                    self.transcript
                        .push_user_stamped(&wr_body, "web_research", now_unix_ms())?;
                    continue;
                }
                if self.headless {
                    self.transcript.push(ResponseItem::user(format!(
                        "Call `commit_probe_plan` (or `dispatch_direct_executor`).\n{}",
                        self.meter.format()
                    )))?;
                    continue;
                }
                let cleaned = strip_think_tags(&resp.output_text()).trim().to_string();
                let reply = if cleaned.is_empty() {
                    if outcome.plan_committed.is_some()
                        || outcome.dispatched_plan_summary.is_some()
                        || outcome.fast_path_summary.is_some()
                    {
                        Some("Got it — builders are on it.".into())
                    } else {
                        None
                    }
                } else {
                    Some(cleaned)
                };
                if let Some(r) = &reply {
                    self.transcript.extend_assistant_output(
                        vec![ResponseItem::assistant(r)],
                        "companion",
                        &eff_model,
                    )?;
                }
                outcome.reply = reply;
                return Ok(outcome);
            }

            let ask_call = if self.headless {
                None
            } else {
                calls.iter().find(|(_, n, _)| n == "ask_question").cloned()
            };
            let non_ask: Vec<(String, String, String)> = calls
                .into_iter()
                .filter(|(_, n, _)| n != "ask_question")
                .collect();

            if non_ask.is_empty() && let Some((ask_cid, _, ask_raw)) = &ask_call {
                let gctx = self.build_guard_ctx(user_message).await;
                let ask_val = extract_json_value(ask_raw).unwrap_or_else(|_| serde_json::json!({}));
                let gv = guard_ask_question(&self.config, self.llm.as_ref(), &gctx, &ask_val).await;
                if !gv.passed {
                    self.note_guard_rejection("ask_question", &gv.failed_modes);
                    self.transcript.extend_assistant_output(out_items, "companion", &eff_model)?;
                    self.transcript.push(ResponseItem::function_call_output(
                        ask_cid,
                        format!("{}\n{}", gv.feedback, self.meter.format()),
                    ))?;
                    continue;
                }
                if !self.ask_call_index.is_multiple_of(2) {
                    self.ask_call_index += 1;
                }
                let even_idx = self.ask_call_index;
                let (call_id1, parsed_draft, out_items1) = decode_ask_response(&resp, even_idx);
                let q = self
                    .complete_ask_question_two_beat(
                        call_id1,
                        parsed_draft,
                        out_items1,
                        even_idx,
                        &instructions,
                        &tools,
                        self.context_limit,
                        &sid,
                    )
                    .await;
                outcome.question = Some(q);
                return Ok(outcome);
            }

            self.transcript
                .extend_assistant_output(out_items, "companion", &eff_model)?;
            let only_async_calls = non_ask
                .iter()
                .all(|(_, n, _)| is_web_research_tool(n) || is_schedule_tool(n));
            let mut async_dispatched = false;
            let mut idx = 0usize;
            while idx < non_ask.len() {
                let gctx = self.build_guard_ctx(user_message).await;
                if non_ask[idx].1 == "bash" {
                    let mut batch = Vec::new();
                    while idx < non_ask.len() && non_ask[idx].1 == "bash" {
                        let (cid, _, raw) = &non_ask[idx];
                        match extract_json_value(raw) {
                            Ok(v) => {
                                let cmd = v.get("command").and_then(Value::as_str).unwrap_or("").to_string();
                                let tsec = v.get("timeout_sec").and_then(Value::as_u64).unwrap_or_else(default_cmd_timeout);
                                let reason = v.get("reason").and_then(Value::as_str).unwrap_or("").to_string();
                                batch.push((cid.clone(), cmd, tsec, reason));
                            }
                            Err(_) => {
                                self.transcript.push(ResponseItem::function_call_output(
                                    cid,
                                    format!("Invalid JSON arguments.\n{}", self.meter.format()),
                                ))?;
                            }
                        }
                        idx += 1;
                    }
                    if !batch.is_empty() {
                        match drv
                            .exec_guarded_bash_batch(
                                GuardAgent::Companion,
                                &self.config,
                                self.llm.as_ref(),
                                &gctx,
                                &mut self.receipt,
                                &batch,
                            )
                            .await
                        {
                            Ok(results) => {
                                for ((cid, ..), (raw_res_opt, out)) in batch.into_iter().zip(results) {
                                    if let Some(raw_res) = raw_res_opt {
                                        on_event(PlanEvent::BashExecuted {
                                            command: raw_res.command,
                                            exit_code: raw_res.exit_code,
                                            timed_out: raw_res.timed_out,
                                        });
                                    } else {
                                        self.note_guard_rejection("bash", &["blocked".into()]);
                                    }
                                    self.meter.context_tokens = self.transcript.estimated_tokens();
                                    self.transcript
                                        .push_tagged_tool_output(&cid, &out, Some(&self.meter))?;
                                }
                            }
                            Err(e) => {
                                for (cid, ..) in batch {
                                    self.transcript.push(ResponseItem::function_call_output(
                                        cid,
                                        format!("bash error: {e}\n{}", self.meter.format()),
                                    ))?;
                                }
                            }
                        }
                    }
                    continue;
                }

                let (cid, name, raw_args) = &non_ask[idx];
                idx += 1;

                if name == "mark_prunable" {
                    let ack = apply_guarded_mark_prunable(
                        GuardAgent::Companion,
                        &self.config,
                        self.llm.as_ref(),
                        &gctx,
                        &mut self.transcript,
                        cid,
                        raw_args,
                    )
                    .await;
                    self.transcript.push(ResponseItem::function_call_output(
                        cid,
                        format!("{ack}\n{}", self.meter.format()),
                    ))?;
                    continue;
                }
                if let Some((dispatched, out)) = handle_web_research_call_guarded(
                    GuardAgent::Companion,
                    &self.config,
                    self.llm.as_ref(),
                    &gctx,
                    &mut self.web,
                    name,
                    raw_args,
                )
                .await
                {
                    if dispatched {
                        self.receipt.web_spawns += 1;
                    }
                    async_dispatched |= dispatched;
                    self.meter.context_tokens = self.transcript.estimated_tokens();
                    self.transcript
                        .push_tagged_tool_output(cid, &out, Some(&self.meter))?;
                    continue;
                }
                if is_schedule_tool(name) {
                    let v = extract_json_value(raw_args).unwrap_or_else(|_| serde_json::json!({}));
                    let gv = guard_schedule(GuardAgent::Companion, &self.config, self.llm.as_ref(), &gctx, &v).await;
                    let out = if gv.passed {
                        let o = self.sched.handle_tool_call(raw_args);
                        async_dispatched |= o.starts_with("ok");
                        o
                    } else {
                        self.note_guard_rejection("schedule", &gv.failed_modes);
                        gv.feedback
                    };
                    self.meter.context_tokens = self.transcript.estimated_tokens();
                    self.transcript
                        .push_tagged_tool_output(cid, &out, Some(&self.meter))?;
                    continue;
                }

                match name.as_str() {
                    "ask_project_fact" => {
                        let v = extract_json_value(raw_args).unwrap_or_else(|_| serde_json::json!({}));
                        let gv = guard_ask_project_fact(&self.config, self.llm.as_ref(), &gctx, &v).await;
                        if !gv.passed {
                            self.note_guard_rejection("ask_project_fact", &gv.failed_modes);
                            self.transcript.push(ResponseItem::function_call_output(
                                cid,
                                format!("{}\n{}", gv.feedback, self.meter.format()),
                            ))?;
                            continue;
                        }
                        let Ok(pkt) = DelegationPacket::parse_and_validate_stage1(&v) else {
                            self.transcript.push(ResponseItem::function_call_output(
                                cid,
                                format!("Invalid DelegationPacket for ask_project_fact.\n{}", self.meter.format()),
                            ))?;
                            continue;
                        };
                        let agent = self
                            .fact_agent
                            .get_or_insert_with(|| ProjectFactAgent::new(&self.config, Arc::clone(&self.llm)));
                        let ans = format!(
                            "{FACT_TOOL_PREFIX}{}",
                            agent
                                .ask_packet(&pkt, "companion", now_unix_ms())
                                .await
                                .unwrap_or_else(|e| format!("Fact check unavailable: {e}"))
                        );
                        self.meter.context_tokens = self.transcript.estimated_tokens();
                        self.transcript
                            .push_tagged_tool_output(cid, &ans, Some(&self.meter))?;
                    }
                    "manage_extension" => {
                        let v = extract_json_value(raw_args).unwrap_or_else(|_| serde_json::json!({}));
                        let gv = guard_manage_extension(&self.config, self.llm.as_ref(), &gctx, &v).await;
                        if !gv.passed {
                            self.note_guard_rejection("manage_extension", &gv.failed_modes);
                            self.transcript.push(ResponseItem::function_call_output(
                                cid,
                                format!("{}\n{}", gv.feedback, self.meter.format()),
                            ))?;
                            continue;
                        }
                        let Ok(pkt) = DelegationPacket::parse_and_validate_stage1(&v) else {
                            self.transcript.push(ResponseItem::function_call_output(
                                cid,
                                format!("Invalid DelegationPacket for manage_extension.\n{}", self.meter.format()),
                            ))?;
                            continue;
                        };
                        let req_toml = pkt.to_toml_string().unwrap_or_else(|_| user_message.trim().to_string());
                        let out = crate::ext_maintainer::run_extension_request(
                            &self.config,
                            Arc::clone(&self.llm),
                            &req_toml,
                        )
                        .await
                        .unwrap_or_else(|e| format!("Extension update failed: {e}"));
                        self.transcript.push(ResponseItem::function_call_output(
                            cid,
                            format!("{}{out}\n{}", crate::ext_maintainer::EXT_TOOL_PREFIX, self.meter.format()),
                        ))?;
                    }
                    "dispatch_direct_executor" => {
                        let v = extract_json_value(raw_args).unwrap_or_else(|_| serde_json::json!({}));
                        let existing_probes = snapshot_probes_compact(&self.config.probes_dir(), &self.config.ledger_path()).len();
                        let gv = guard_dispatch_direct_executor(&self.config, self.llm.as_ref(), &gctx, existing_probes, &v).await;
                        if !gv.passed {
                            self.note_guard_rejection("dispatch_direct_executor", &gv.failed_modes);
                            self.transcript.push(ResponseItem::function_call_output(
                                cid,
                                format!("{}\n{}", gv.feedback, self.meter.format()),
                            ))?;
                            continue;
                        }
                        let Ok(args) = serde_json::from_value::<DispatchDirectArgs>(v) else {
                            self.transcript.push(ResponseItem::function_call_output(
                                cid,
                                format!("Invalid tool args for dispatch_direct_executor.\n{}", self.meter.format()),
                            ))?;
                            continue;
                        };
                        on_event(PlanEvent::FastPathStarted {
                            summary: args.summary.clone(),
                        });
                        match FastPathSession::start_with_evaluator(
                            self.config.clone(),
                            Arc::clone(&self.llm),
                            self.evaluator.clone(),
                            self.approver.clone(),
                            &args.packet,
                        )
                        .await
                        {
                            Ok((_s, FastPathOutcome::CleanPass { summary: es, probes })) => {
                                let msg = format!(
                                    "FAST PATH COMPLETE (0 regressions): {} ({es})",
                                    args.summary
                                );
                                self.fast_path_done = Some(msg.clone());
                                self.transcript.push(ResponseItem::function_call_output(
                                    cid,
                                    format!("{PLAN_TOOL_PREFIX} {msg}\n{}", self.meter.format()),
                                ))?;
                                outcome.fast_path_summary = Some(msg.clone());
                                outcome.plan_committed = Some(PlanCommitOutcome {
                                    summary: msg.clone(),
                                    probes,
                                });
                                if self.headless {
                                    on_event(PlanEvent::Finished {
                                        summary: msg,
                                        probes_found: outcome
                                            .plan_committed
                                            .as_ref()
                                            .map(|p| p.probes.len())
                                            .unwrap_or(0),
                                    });
                                    return Ok(outcome);
                                }
                            }
                            Ok((
                                s,
                                FastPathOutcome::Regressions {
                                    blackbox_report,
                                    failing_probes,
                                    ..
                                },
                            )) => {
                                on_event(PlanEvent::FastPathReviewing {
                                    failing_count: failing_probes.len().max(1),
                                });
                                fast_sess = Some(s);
                                self.transcript.push(ResponseItem::function_call_output(
                                    cid,
                                    format!("{blackbox_report}\n{}", self.meter.format()),
                                ))?;
                            }
                            Err(e) => {
                                self.transcript.push(ResponseItem::function_call_output(
                                    cid,
                                    format!(
                                        "FAST PATH UNAVAILABLE: {e}\nUse `commit_probe_plan` instead.\n{}",
                                        self.meter.format()
                                    ),
                                ))?;
                            }
                        }
                    }
                    "review_direct_executor_failures" => {
                        let v = extract_json_value(raw_args).unwrap_or_else(|_| serde_json::json!({}));
                        let gv = guard_review_direct_failures(&self.config, self.llm.as_ref(), &gctx, &v).await;
                        if !gv.passed {
                            self.note_guard_rejection("review_direct_executor_failures", &gv.failed_modes);
                            self.transcript.push(ResponseItem::function_call_output(
                                cid,
                                format!("{}\n{}", gv.feedback, self.meter.format()),
                            ))?;
                            continue;
                        }
                        let Ok(args) = serde_json::from_value::<ReviewDirectArgs>(v) else {
                            self.transcript.push(ResponseItem::function_call_output(
                                cid,
                                format!("Invalid tool args for review_direct_executor_failures.\n{}", self.meter.format()),
                            ))?;
                            continue;
                        };
                        if args.abort_to_full_spec {
                            fast_sess = None;
                            self.transcript.push(ResponseItem::function_call_output(
                                cid,
                                format!("Fast-path branch discarded. Call `commit_probe_plan`.\n{}", self.meter.format()),
                            ))?;
                            continue;
                        }
                        let Some(fs_sess) = fast_sess.as_mut() else {
                            self.transcript.push(ResponseItem::function_call_output(
                                cid,
                                format!("No active fast-path session; call `dispatch_direct_executor` or `commit_probe_plan`.\n{}", self.meter.format()),
                            ))?;
                            continue;
                        };
                        match fs_sess
                            .apply_review(args.accept_update_probes, Some(args.reject_feedback.as_str()))
                            .await
                        {
                            Ok(FastPathOutcome::CleanPass { summary: es, probes }) => {
                                drop(fast_sess.take());
                                let msg = format!("FAST PATH COMPLETE after review (0 regressions): {es}");
                                self.fast_path_done = Some(msg.clone());
                                self.transcript.push(ResponseItem::function_call_output(
                                    cid,
                                    format!("{PLAN_TOOL_PREFIX} {msg}\n{}", self.meter.format()),
                                ))?;
                                outcome.fast_path_summary = Some(msg.clone());
                                outcome.plan_committed = Some(PlanCommitOutcome {
                                    summary: msg.clone(),
                                    probes,
                                });
                                if self.headless {
                                    on_event(PlanEvent::Finished {
                                        summary: msg,
                                        probes_found: outcome
                                            .plan_committed
                                            .as_ref()
                                            .map(|p| p.probes.len())
                                            .unwrap_or(0),
                                    });
                                    return Ok(outcome);
                                }
                            }
                            Ok(FastPathOutcome::Regressions { blackbox_report, .. }) => {
                                self.transcript.push(ResponseItem::function_call_output(
                                    cid,
                                    format!("{blackbox_report}\n{}", self.meter.format()),
                                ))?;
                            }
                            Err(e) => {
                                fast_sess = None;
                                self.transcript.push(ResponseItem::function_call_output(
                                    cid,
                                    format!("FAST PATH REVIEW ERROR (branch discarded): {e}\nFall back to `commit_probe_plan`.\n{}", self.meter.format()),
                                ))?;
                            }
                        }
                    }
                    "commit_probe_plan" => {
                        let v = extract_json_value(raw_args).unwrap_or_else(|_| serde_json::json!({}));
                        let gv = guard_commit_probe_plan(&self.config, self.llm.as_ref(), &gctx, &v).await;
                        if !gv.passed {
                            self.note_guard_rejection("commit_probe_plan", &gv.failed_modes);
                            self.transcript.push(ResponseItem::function_call_output(
                                cid,
                                format!("{}\n{}", gv.feedback, self.meter.format()),
                            ))?;
                            continue;
                        }
                        let Ok(args) = serde_json::from_value::<CommitProbePlanArgs>(v) else {
                            self.transcript.push(ResponseItem::function_call_output(
                                cid,
                                format!("Invalid tool args for commit_probe_plan.\n{}", self.meter.format()),
                            ))?;
                            continue;
                        };
                        fast_sess = None;
                        if args.upsert_probes.is_empty() {
                            let _ = self.active_hub.apply_plan(
                                self.config.clone(),
                                Arc::clone(&self.llm),
                                Vec::new(),
                                &args.remove_probes,
                            );
                            let (fb, ok, existing) =
                                validate_probes_dir(&self.config, step == max_steps, on_event).await?;
                            self.transcript.push(ResponseItem::function_call_output(
                                cid,
                                format!("{PLAN_TOOL_PREFIX} {fb}\n{}", self.meter.format()),
                            ))?;
                            if ok {
                                let probes = existing.unwrap_or_default();
                                outcome.plan_committed = Some(PlanCommitOutcome {
                                    summary: args.summary.clone(),
                                    probes,
                                });
                                if self.headless {
                                    on_event(PlanEvent::Finished {
                                        summary: args.summary,
                                        probes_found: outcome
                                            .plan_committed
                                            .as_ref()
                                            .map(|p| p.probes.len())
                                            .unwrap_or(0),
                                    });
                                    return Ok(outcome);
                                }
                            }
                            continue;
                        }
                        let planned_names: Vec<String> =
                            args.upsert_probes.iter().map(|p| p.probe_name.clone()).collect();
                        on_event(PlanEvent::HardeningStarted {
                            probes: planned_names.clone(),
                        });
                        let waiters = self.active_hub.apply_plan(
                            self.config.clone(),
                            Arc::clone(&self.llm),
                            args.upsert_probes,
                            &args.remove_probes,
                        );
                        // Non-blocking TUI dispatch: hand waiters to background runner so Companion
                        // replies immediately while Specifier-Exploiter loops + Executors run!
                        if let Some(cb) = &on_plan {
                            let n = planned_names.len();
                            cb(DispatchedPlan {
                                summary: args.summary.clone(),
                                probe_names: planned_names,
                                waiters,
                                hub: Arc::clone(&self.active_hub),
                            });
                            outcome.dispatched_plan_summary = Some(args.summary);
                            self.transcript.push(ResponseItem::function_call_output(
                                cid,
                                format!("{PLAN_TOOL_PREFIX} ok ({n} Specifier-Exploiter loop(s) dispatched)"),
                            ))?;
                            continue;
                        }
                        // Blocking CLI / headless / test dispatch: await initial Probe compilation.
                        match ProbeHub::wait_ready(waiters).await {
                            Ok(authored) => {
                                let pdir = self.config.probes_dir();
                                LivingLedger::update_locked(&self.config.ledger_path(), |prev| {
                                    Ok(LivingLedger::reconcile_from_probes_dir(&pdir, &prev)?.0)
                                })?;
                                let (pdir2, wdir2, cdir2) = (
                                    self.config.probes_dir(),
                                    self.config.workspace_dir.clone(),
                                    self.config.cache_dir.join("probe_bins"),
                                );
                                let all = tokio::task::spawn_blocking(move || {
                                    discover_probes_in_dir(&pdir2, &wdir2, &cdir2)
                                })
                                .await
                                .ok()
                                .and_then(|r| r.ok())
                                .unwrap_or(authored);
                                self.last_probe_snapshot = Some(snapshot_probes_compact(
                                    &self.config.probes_dir(),
                                    &self.config.ledger_path(),
                                ));
                                let count = all.len();
                                self.transcript.push(ResponseItem::function_call_output(
                                    cid,
                                    format!(
                                        "{PLAN_TOOL_PREFIX} ok ({count} Probe(s) compiled; Specifier-Exploiter loop active)\n{}",
                                        self.meter.format()
                                    ),
                                ))?;
                                outcome.plan_committed = Some(PlanCommitOutcome {
                                    summary: args.summary.clone(),
                                    probes: all,
                                });
                                if self.headless {
                                    on_event(PlanEvent::Finished {
                                        summary: args.summary,
                                        probes_found: count,
                                    });
                                    return Ok(outcome);
                                }
                            }
                            Err(e) => {
                                author_failures += 1;
                                on_event(PlanEvent::ValidationFailed {
                                    errors: vec![e.to_string()],
                                });
                                if author_failures >= MAX_PROBE_AUTHOR_RETRIES {
                                    let msg = format!(
                                        "PROBE AUTHORING FAILED after {author_failures} attempts: {e}"
                                    );
                                    self.transcript.push(ResponseItem::function_call_output(
                                        cid,
                                        format!("{msg}\n{}", self.meter.format()),
                                    ))?;
                                    return Err(anyhow!(msg));
                                }
                                self.transcript.push(ResponseItem::function_call_output(
                                    cid,
                                    format!(
                                        "PROBE AUTHORING FAILED (attempt {author_failures}/{MAX_PROBE_AUTHOR_RETRIES}): {e}\nFix the plan and call `commit_probe_plan` again.\n{}",
                                        self.meter.format()
                                    ),
                                ))?;
                            }
                        }
                    }
                    other => {
                        self.transcript.push(ResponseItem::function_call_output(
                            cid,
                            format!("Unknown tool `{other}`.\n{}", self.meter.format()),
                        ))?;
                    }
                }
            }

            if let Some((ask_cid, _, ask_raw)) = ask_call {
                if !self.ask_call_index.is_multiple_of(2) {
                    self.ask_call_index += 1;
                }
                let even_idx = self.ask_call_index;
                let parsed_draft = parse_ask_args(&ask_raw);
                let q = self
                    .complete_ask_question_two_beat(
                        ask_cid,
                        parsed_draft,
                        Vec::new(),
                        even_idx,
                        &instructions,
                        &tools,
                        self.context_limit,
                        &sid,
                    )
                    .await;
                outcome.question = Some(q);
                return Ok(outcome);
            }

            if only_async_calls
                && async_dispatched
                && self.web.active_count() > 0
                && let Some(n) = sleep_until_next_result(&mut self.web).await
            {
                let _ = self.sched.notify_event("web_research");
                let wr_body = format!(
                    "[WebResearch {} {}]:\n{}",
                    n.research_id,
                    if n.ok { "done" } else { "error" },
                    n.report
                );
                self.transcript
                    .push_user_stamped(&wr_body, "web_research", now_unix_ms())?;
            }
        }

        if !self.headless {
            let fallback = if outcome.plan_committed.is_some()
                || outcome.dispatched_plan_summary.is_some()
            {
                "Got it — builders are on it.".to_string()
            } else {
                "I finished checking that—let me know what you'd like to do next.".to_string()
            };
            self.transcript.extend_assistant_output(
                vec![ResponseItem::assistant(&fallback)],
                "companion",
                &model,
            )?;
            outcome.reply = Some(fallback);
        }
        Ok(outcome)
    }

    #[allow(clippy::too_many_arguments)]
    async fn complete_ask_question_two_beat(
        &mut self,
        call_id1: String,
        parsed_draft: AskQuestionArgs,
        out_items1: Vec<ResponseItem>,
        even_idx: usize,
        instructions: &str,
        tools: &[crate::openai_types::ToolDefinition],
        budget: usize,
        sid: &str,
    ) -> ClarifyingQuestion {
        let clone_prediction = if let Some(clone) = &self.clone {
            let sys = format!(
                "Answer in 1st person as the user based on their standing preferences.{}",
                crate::prompts::persona_block(&self.persona)
            );
            clone
                .predict(
                    &sys,
                    &format_question_with_options(&parsed_draft.question, &parsed_draft.options),
                )
                .await
                .ok()
        } else {
            None
        };

        let comp_model = self.config.companion_model.clone();
        let final_reply = if let Some(pred) = &clone_prediction {
            let _ = self
                .transcript
                .extend_assistant_output(out_items1, "companion", &comp_model);
            let _ = self.transcript.push(ResponseItem::function_call_output(
                &call_id1,
                format!("{CLONE_TOOL_PREFIX}{even_idx}]: {pred}"),
            ));
            self.ask_call_index += 1;
            let odd_idx = self.ask_call_index;
            let input2 = self.build_input_window(instructions, budget);
            let refined = match self
                .llm
                .respond(
                    ResponseRequest::new(&self.config.companion_model, &input2)
                        .with_instructions(instructions)
                        .with_tools(tools, ToolChoice::Named("ask_question".into()))
                        .with_session_id(sid),
                )
                .await
            {
                Ok(r2) => {
                    let eff2 = r2.effective_model(&comp_model);
                    let (cid2, args2, out2) = decode_ask_response(&r2, odd_idx);
                    let _ = self
                        .transcript
                        .extend_assistant_output(out2, "companion", &eff2);
                    self.pending_call_id = Some(cid2);
                    args2
                }
                Err(_) => {
                    let fid = format!("ask_{odd_idx}");
                    let _ = self.transcript.extend_assistant_output(
                        vec![ResponseItem::function_call(
                            &fid,
                            "ask_question",
                            serde_json::to_string(&parsed_draft).unwrap_or_default(),
                        )],
                        "companion",
                        &comp_model,
                    );
                    self.pending_call_id = Some(fid);
                    parsed_draft
                }
            };
            self.ask_call_index += 1;
            refined
        } else {
            let _ = self
                .transcript
                .extend_assistant_output(out_items1, "companion", &comp_model);
            self.pending_call_id = Some(call_id1);
            self.ask_call_index += 2;
            parsed_draft
        };

        ClarifyingQuestion {
            question: final_reply.question,
            options: final_reply.options,
            multi_select: final_reply.multi_select,
            note_prompt: final_reply.note_prompt,
            clone_prediction,
        }
    }

    /// Two-beat `ask_question` loop: even calls query User Clone; odd calls refine for the User.
    pub async fn draft_next_question(&mut self) -> Result<ClarifyingQuestion> {
        validate_model_id(&self.config.companion_model)?;
        let sid = self.session_id();
        let ws_dir = self.config.workspace_dir.clone();
        let (instructions, tools, _drv) = self.prepare_runtime(&ws_dir).await;
        if !self.ask_call_index.is_multiple_of(2) {
            self.ask_call_index += 1;
        }
        let even_idx = self.ask_call_index;
        let mut draft_resp = None;
        let max_rounds = crate::config::effective_step_limit(self.config.max_specifier_turns);
        for round in 0..max_rounds {
            let input = self.build_input_window(&instructions, self.context_limit);
            let choice = if round + 1 == max_rounds {
                ToolChoice::Named("ask_question".into())
            } else {
                ToolChoice::Required
            };
            let resp = self
                .llm
                .respond(
                    ResponseRequest::new(&self.config.companion_model, &input)
                        .with_instructions(&instructions)
                        .with_tools(&tools, choice)
                        .with_session_id(&sid),
                )
                .await?;
            let side_calls: Vec<(String, String, String)> = resp
                .function_calls()
                .into_iter()
                .filter(|(_, n, _)| matches!(*n, "ask_project_fact" | "manage_extension" | "schedule"))
                .map(|(id, n, a)| (id.to_string(), n.to_string(), a.to_string()))
                .collect();
            if !side_calls.is_empty() && round + 1 < max_rounds {
                let eff_model = resp.effective_model(&self.config.companion_model);
                let out_items: Vec<ResponseItem> = resp
                    .output
                    .iter()
                    .filter(|it| {
                        matches!(it, ResponseItem::Reasoning { .. } | ResponseItem::FunctionCall { .. })
                    })
                    .cloned()
                    .collect();
                self.transcript
                    .extend_assistant_output(out_items, "companion", &eff_model)?;
                for (cid, name, raw_args) in side_calls {
                    let gctx = self.build_guard_ctx("").await;
                    let v = extract_json_value(&raw_args).unwrap_or_else(|_| serde_json::json!({}));
                    let out = if is_schedule_tool(&name) {
                        let gv = guard_schedule(GuardAgent::Companion, &self.config, self.llm.as_ref(), &gctx, &v).await;
                        if gv.passed { self.sched.handle_tool_call(&raw_args) } else { gv.feedback }
                    } else if name == "manage_extension" {
                        let gv = guard_manage_extension(&self.config, self.llm.as_ref(), &gctx, &v).await;
                        if !gv.passed {
                            gv.feedback
                        } else if let Ok(pkt) = DelegationPacket::parse_and_validate_stage1(&v) {
                            let req = pkt.to_toml_string().unwrap_or(raw_args);
                            let res = crate::ext_maintainer::run_extension_request(
                                &self.config,
                                Arc::clone(&self.llm),
                                &req,
                            )
                            .await
                            .unwrap_or_else(|e| format!("Extension update failed: {e}"));
                            format!("{}{res}", crate::ext_maintainer::EXT_TOOL_PREFIX)
                        } else {
                            "Invalid DelegationPacket for manage_extension.".into()
                        }
                    } else {
                        let gv = guard_ask_project_fact(&self.config, self.llm.as_ref(), &gctx, &v).await;
                        if !gv.passed {
                            gv.feedback
                        } else if let Ok(pkt) = DelegationPacket::parse_and_validate_stage1(&v) {
                            let agent = self
                                .fact_agent
                                .get_or_insert_with(|| ProjectFactAgent::new(&self.config, Arc::clone(&self.llm)));
                            format!(
                                "{FACT_TOOL_PREFIX}{}",
                                agent
                                    .ask_packet(&pkt, "companion", now_unix_ms())
                                    .await
                                    .unwrap_or_else(|e| format!("Fact check unavailable: {e}"))
                            )
                        } else {
                            "Invalid DelegationPacket for ask_project_fact.".into()
                        }
                    };
                    self.transcript
                        .push_tagged_tool_output(&cid, &out, Some(&self.meter))?;
                }
                continue;
            }
            if let Some((qcid, _, qargs)) = resp.function_calls().into_iter().find(|(_, n, _)| *n == "ask_question") {
                let qcid = qcid.to_string();
                let qargs = qargs.to_string();
                let gctx = self.build_guard_ctx("").await;
                let v = extract_json_value(&qargs).unwrap_or_else(|_| serde_json::json!({}));
                let gv = guard_ask_question(&self.config, self.llm.as_ref(), &gctx, &v).await;
                if !gv.passed && round + 1 < max_rounds {
                    let eff_model = resp.effective_model(&self.config.companion_model);
                    let out_items: Vec<ResponseItem> = resp
                        .output
                        .iter()
                        .filter(|it| matches!(it, ResponseItem::Reasoning { .. } | ResponseItem::FunctionCall { .. }))
                        .cloned()
                        .collect();
                    self.transcript.extend_assistant_output(out_items, "companion", &eff_model)?;
                    self.transcript.push_tagged_tool_output(&qcid, &gv.feedback, Some(&self.meter))?;
                    continue;
                }
            }
            draft_resp = Some(resp);
            break;
        }
        let draft_resp = draft_resp.expect("companion loop always yields a draft response");
        let (call_id1, parsed_draft, out_items1) = decode_ask_response(&draft_resp, even_idx);
        Ok(self
            .complete_ask_question_two_beat(
                call_id1,
                parsed_draft,
                out_items1,
                even_idx,
                &instructions,
                &tools,
                self.context_limit,
                &sid,
            )
            .await)
    }

    pub fn build_input_window(&self, instructions: &str, budget: usize) -> Vec<ResponseItem> {
        let base_tokens = instructions.len().div_ceil(4) + 16;
        let items = compact_companion_items(self.history(), budget.saturating_sub(base_tokens));
        project_pending_questions_for_wire(items)
    }

    pub async fn ingest_user_answer(
        &mut self,
        question: &ClarifyingQuestion,
        answer: &UserAnswer,
        rag: Option<(&mut RagStore, &dyn Embedder)>,
        jsonl_path: Option<&Path>,
        project: &str,
        chat_id: &str,
    ) -> Result<TurnSummary> {
        let (response, thinking) = (answer.formatted_response(), answer.thinking_text(""));
        self.turns_summarized += 1;
        let human_qa = if let Some(note) = &answer.note {
            format!("Q: {}\nUser answer: {response}\nUser reasoning: {note}", question.question)
        } else {
            format!("Q: {}\nUser answer: {response}", question.question)
        };
        self.human_turns.push(human_qa);
        system_log::emit(
            self.config.project_id.as_deref(),
            self.config.conversation_id.as_deref(),
            SystemEventKind::UserMessage {
                channel: "ask_question_answer".into(),
                chars: response.len() + thinking.len(),
                attachments: 0,
            },
        );
        let user_turn_msg = if let Some(note) = &answer.note {
            format!("{USER_ANSWER_PREFIX}{response}\n[User Reasoning (<think>)]: {note}")
        } else {
            format!("{USER_ANSWER_PREFIX}{response}")
        };
        let ans_now = now_unix_ms();
        if let Some(call_id) = self.pending_call_id.take() {
            let is_last = matches!(
                self.transcript.items.last(),
                Some(ResponseItem::FunctionCall { call_id: last_id, .. }) if last_id == &call_id
            );
            if is_last {
                let stamped = stamp_message_with_meta(&user_turn_msg, "user", ans_now, ans_now);
                self.transcript.push_with_meta(
                    ResponseItem::function_call_output(call_id, stamped),
                    Some(ItemMeta::message("user", ans_now, ans_now)),
                )?;
            } else {
                let chrono_msg = if let Some(note) = &answer.note {
                    format!(
                        "{USER_ANSWER_PREFIX}[On \"{}\"]: {response}\n[User Reasoning (<think>)]: {note}",
                        question.question
                    )
                } else {
                    format!("{USER_ANSWER_PREFIX}[On \"{}\"]: {response}", question.question)
                };
                self.transcript.push_user_stamped(&chrono_msg, "user", ans_now)?;
            }
        } else {
            self.transcript
                .push_user_stamped(&user_turn_msg, "user", ans_now)?;
        }

        let mut media_paths = Vec::new();
        for entry in fs::read_dir(self.config.conversation_dir.join("attachments"))
            .into_iter()
            .flatten()
            .flatten()
        {
            let p = entry.path();
            if self.ingested_attachments.insert(p.clone())
                && let Some(stored) =
                    ingest_image_ref(&UserSettings::data_dir(), &p.to_string_lossy())
            {
                media_paths.push(stored);
            }
        }
        if let Some(path) = jsonl_path {
            record_qa_turn_with_media(
                rag,
                path,
                project,
                chat_id,
                &question.question,
                &question.options,
                &response,
                thinking,
                &media_paths,
            )?;
        } else if let Some((store, emb)) = rag {
            let b64s: Vec<String> = media_paths
                .iter()
                .filter_map(|m| resolve_media_to_base64(&UserSettings::data_dir(), m))
                .collect();
            store.add_message_multimodal(
                emb,
                project,
                chat_id,
                &question.question,
                &response,
                thinking,
                "companion_qa",
                &media_paths,
                &b64s,
            )?;
        }
        Ok(TurnSummary {
            turn_no: self.turns_summarized,
            question: question.question.clone(),
            response,
            note: answer.note.clone(),
            media_paths,
        })
    }
}

fn build_companion_sys(
    config: &MochiConfig,
    persona: &str,
    headless: bool,
    full_log: Option<&str>,
) -> String {
    companion_system_prompt(
        persona,
        &config.workspace_dir.display().to_string(),
        &config.conv_scratchpad_dir().display().to_string(),
        &config.project_scratchpad_dir().display().to_string(),
        &config.conv_assets_dir().display().to_string(),
        &config.extensions_dir().display().to_string(),
        &config.ephemeral_extensions_dir().display().to_string(),
        config.web_research_enabled,
        headless,
        full_log,
    )
}

pub fn parse_clarifying_question(
    raw_args: &str,
    clone_prediction: Option<String>,
) -> Option<ClarifyingQuestion> {
    let v = extract_json_value(raw_args).ok()?;
    let args = serde_json::from_value::<AskQuestionArgs>(v).ok()?;
    if args.question.trim().is_empty() {
        return None;
    }
    Some(ClarifyingQuestion {
        question: args.question,
        options: args.options,
        multi_select: args.multi_select,
        note_prompt: args.note_prompt,
        clone_prediction,
    })
}

fn parse_ask_args(args_str: &str) -> AskQuestionArgs {
    extract_json_value(args_str)
        .ok()
        .and_then(|v| serde_json::from_value::<AskQuestionArgs>(v).ok())
        .unwrap_or_else(|| AskQuestionArgs {
            question: args_str.trim().to_string(),
            options: Vec::new(),
            multi_select: false,
            note_prompt: default_note_prompt(),
        })
}

fn decode_ask_response(
    resp: &ModelResponse,
    idx: usize,
) -> (String, AskQuestionArgs, Vec<ResponseItem>) {
    if let Some((cid, _, args_str)) = resp.function_calls().first() {
        let args = parse_ask_args(args_str);
        let preserved: Vec<ResponseItem> = resp
            .output
            .iter()
            .filter(|it| {
                matches!(it, ResponseItem::Reasoning { .. } | ResponseItem::FunctionCall { .. })
            })
            .cloned()
            .collect();
        return ((*cid).to_string(), args, preserved);
    }
    let cleaned = strip_think_tags(&resp.output_text());
    let args = extract_json_value(&cleaned)
        .ok()
        .and_then(|v| serde_json::from_value::<AskQuestionArgs>(v).ok())
        .unwrap_or_else(|| AskQuestionArgs {
            question: cleaned.trim().to_string(),
            options: Vec::new(),
            multi_select: false,
            note_prompt: default_note_prompt(),
        });
    let id = format!("ask_{idx}");
    let fc = ResponseItem::function_call(
        &id,
        "ask_question",
        serde_json::to_string(&args).unwrap_or_default(),
    );
    (id, args, vec![fc])
}

pub fn load_history_records(path: &Path) -> Vec<TranscriptRecord> {
    let Ok(raw) = fs::read_to_string(path) else {
        return Vec::new();
    };
    raw.lines()
        .filter_map(|l| serde_json::from_str::<TranscriptRecord>(l.trim()).ok())
        .collect()
}

pub fn load_history_file(path: &Path) -> Vec<ResponseItem> {
    load_history_records(path)
        .into_iter()
        .map(|r| r.item)
        .collect()
}

/// Companion context compaction when history exceeds `budget`:
/// 1. Strips Clone-beat `ask_question` calls, their prediction outputs, and draft reasoning.
/// 2. Halves Q&A turns (keeping the last half) and keeps only items at or after the oldest kept turn.
pub fn compact_companion_items(history: &[ResponseItem], budget: usize) -> Vec<ResponseItem> {
    let total_tokens = |xs: &[ResponseItem]| -> usize {
        xs.iter().map(ResponseItem::estimated_tokens).sum()
    };
    if total_tokens(history) <= budget {
        return history.to_vec();
    }
    let clone_call_ids: HashSet<&str> = history
        .iter()
        .filter_map(|it| match it {
            ResponseItem::FunctionCallOutput { call_id, output }
                if output.starts_with(CLONE_TOOL_PREFIX) =>
            {
                Some(call_id.as_str())
            }
            _ => None,
        })
        .collect();
    let mut stripped: Vec<ResponseItem> = Vec::with_capacity(history.len());
    for (i, item) in history.iter().enumerate() {
        match item {
            ResponseItem::FunctionCall { call_id, .. }
                if clone_call_ids.contains(call_id.as_str()) => {}
            ResponseItem::FunctionCallOutput { call_id, .. }
                if clone_call_ids.contains(call_id.as_str()) => {}
            ResponseItem::Reasoning { .. }
                if matches!(
                    history.get(i + 1),
                    Some(ResponseItem::FunctionCall { call_id, .. })
                        if clone_call_ids.contains(call_id.as_str())
                ) => {}
            other => stripped.push(other.clone()),
        }
    }
    let mut slice: &[ResponseItem] = &stripped;
    let find_qa_starts = |xs: &[ResponseItem]| -> Vec<usize> {
        let answered_ids: HashSet<&str> = xs
            .iter()
            .filter_map(|it| match it {
                ResponseItem::FunctionCallOutput { call_id, output }
                    if output.starts_with(USER_ANSWER_PREFIX) || output == PENDING_WIRE_NOTE =>
                {
                    Some(call_id.as_str())
                }
                _ => None,
            })
            .collect();
        xs.iter()
            .enumerate()
            .filter_map(|(idx, it)| match it {
                ResponseItem::FunctionCall { call_id, name, .. }
                    if name == "ask_question" && answered_ids.contains(call_id.as_str()) =>
                {
                    Some(idx)
                }
                _ => None,
            })
            .collect()
    };
    while total_tokens(slice) > budget {
        let qa_starts = find_qa_starts(slice);
        if qa_starts.len() >= 2 {
            let keep = qa_starts.len() / 2;
            slice = &slice[qa_starts[qa_starts.len() - keep]..];
            continue;
        }
        let msg_starts: Vec<usize> = slice
            .iter()
            .enumerate()
            .filter_map(|(idx, it)| {
                matches!(it, ResponseItem::Message { role: MessageRole::User, .. }).then_some(idx)
            })
            .collect();
        if msg_starts.len() >= 2 {
            let keep = msg_starts.len() / 2;
            slice = &slice[msg_starts[msg_starts.len() - keep]..];
            continue;
        }
        break;
    }
    let mut start = 0usize;
    while start < slice.len() && slice[start].is_function_call_output() {
        start += 1;
    }
    slice[start..].to_vec()
}

fn project_pending_questions_for_wire(items: Vec<ResponseItem>) -> Vec<ResponseItem> {
    let answered: HashSet<String> = items
        .iter()
        .filter_map(|it| match it {
            ResponseItem::FunctionCallOutput { call_id, .. } => Some(call_id.clone()),
            _ => None,
        })
        .collect();
    let len = items.len();
    let mut out = Vec::with_capacity(len + 1);
    for (i, item) in items.into_iter().enumerate() {
        let cid = match &item {
            ResponseItem::FunctionCall { call_id, name, .. }
                if name == "ask_question" && !answered.contains(call_id) && i + 1 < len =>
            {
                Some(call_id.clone())
            }
            _ => None,
        };
        out.push(item);
        if let Some(id) = cid {
            out.push(ResponseItem::function_call_output(id, PENDING_WIRE_NOTE));
        }
    }
    out
}
