use crate::{
    agent_runtime::{CommonToolOutcome, ContextGate, RejectedCallBreaker, close_skipped_calls, collect_bash_batch, dispatch_common_tool, flush_breaker_redirect, push_web_notification, reconcile_ledger_locked, record_bash_batch_results},
    clone::CloneBackend, clone_data::{format_question_with_options, record_qa_turn_with_media},
    config::{MochiConfig, UserSettings, effective_step_limit, load_persona, validate_model_id}, embedder::Embedder,
    envelope::{Entity, EnvelopeEvent, EnvelopeMeta, ReplyChannel, parse_envelope, render_envelope},
    ext_router::AgentRole, ext_runtime::AgentExtensions, fast_path::{FastPathOutcome, FastPathSession},
    freehand::{FreehandDriver, normalize_tool_calls}, ledger::LivingLedger,
    llm::{ItemMeta, LlmClient, MessageRole, ModelResponse, ResourceMeter, ResponseItem, ResponseRequest, TextDeltaCallback, ToolChoice, TranscriptRecord, compact_middle_str, now_unix_ms},
    media::{ingest_image_ref, resolve_media_to_base64}, openai_types::ToolDefinition,
    probe_hub::{LoadedProbes, PlanEvent, ProbeHub, ProbePlanItem, ProbeReadyWaiter, snapshot_probes_compact, validate_probes_dir},
    prompts::{companion_system_prompt, extract_json_value, strip_think_tags}, protocol::DelegationPacket, rag::RagStore,
    research::{FACT_TOOL_PREFIX, ProjectFactAgent}, rust_probe::discover_probes_in_dir_caged,
    sandbox::{PermissionApprover, SandboxPolicy}, scheduler::{ScheduleManager, is_schedule_tool},
    system_log::{self, SystemEventKind},
    tool_guard::{AgentReceipt, GuardAgent, GuardContext, guard_ask_project_fact, guard_ask_question, guard_commit_probe_plan, guard_dispatch_direct_executor, guard_manage_extension, guard_review_direct_failures, guard_schedule, record_stage1_block},
    tools::companion_tools, transcript::Transcript,
    web_research::{WebResearchManager, WebToolkit, is_web_research_tool, sleep_until_next_result},
};
use anyhow::{Context, Result, anyhow};
use serde::{Deserialize, Serialize};
use std::{collections::{BTreeMap, HashSet}, fs, path::{Path, PathBuf}, sync::Arc};

const MAX_PROBE_AUTHOR_RETRIES: usize = 3;

const WORKSPACE_LAYOUT_SKIP_DIRS: [&str; 17] = [
    ".git", ".mochi", ".spec_cache", "target", "node_modules", ".venv", "venv",
    "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", "dist", "build",
    "worktrees", ".next", ".cache", "vendor",
];
const WORKSPACE_LAYOUT_MAX_SCAN: usize = 500;
const WORKSPACE_LAYOUT_MAX_DISPLAY: usize = 40;

/// Deterministic, zero-content-read workspace path map injected ONCE on Companion's Turn-1 envelope.
pub fn format_workspace_layout(workspace_dir: &Path) -> String {
    let mut files = Vec::new();
    let mut visited = 0usize;
    let mut truncated = false;
    for ent in walkdir::WalkDir::new(workspace_dir)
        .follow_links(false)
        .into_iter()
        .filter_entry(|e| {
            e.depth() == 0
                || !e.file_type().is_dir()
                || !WORKSPACE_LAYOUT_SKIP_DIRS.contains(&e.file_name().to_string_lossy().as_ref())
        })
        .flatten()
    {
        if ent.depth() == 0 { continue; }
        visited += 1;
        if visited > WORKSPACE_LAYOUT_MAX_SCAN { truncated = true; break; }
        if !ent.file_type().is_file() { continue; }
        if let Ok(rel) = ent.path().strip_prefix(workspace_dir) {
            let s = rel.to_string_lossy().replace('\\', "/");
            if !s.is_empty() { files.push(s); }
        }
    }
    if files.is_empty() {
        return "[Workspace layout: empty directory (0 files)]".into();
    }
    files.sort();
    let total = files.len();
    let count_lbl = if truncated { format!("{total}+ files") } else if total == 1 { "1 file".into() } else { format!("{total} files") };
    if !truncated && total <= WORKSPACE_LAYOUT_MAX_DISPLAY {
        return format!("[Workspace layout ({count_lbl}): {}]", files.join(", "));
    }
    let mut top_files: Vec<String> = Vec::new();
    let mut top_dirs: BTreeMap<String, Vec<&str>> = BTreeMap::new();
    for f in &files {
        match f.split_once('/') {
            None => top_files.push(f.clone()),
            Some((dir, rest)) => top_dirs.entry(dir.to_string()).or_default().push(rest),
        }
    }
    let dominant: Option<String> = top_dirs.iter()
        .find(|(_, v)| v.len() * 10 > total * 7)
        .map(|(k, _)| k.clone());
    let mut items: Vec<String> = top_files;
    for (dir, subs) in &top_dirs {
        let mut expanded = false;
        if dominant.as_deref() == Some(dir.as_str()) {
            let mut sub_files: Vec<String> = Vec::new();
            let mut sub_dirs: BTreeMap<String, usize> = BTreeMap::new();
            for r in subs {
                match r.split_once('/') {
                    None => sub_files.push(format!("{dir}/{r}")),
                    Some((sd, _)) => *sub_dirs.entry(format!("{dir}/{sd}/")).or_default() += 1,
                }
            }
            if sub_files.len() + sub_dirs.len() <= 20 {
                items.extend(sub_files);
                for (sd, cnt) in sub_dirs { items.push(format!("{sd} ({cnt})")); }
                expanded = true;
            }
        }
        if !expanded {
            items.push(format!("{dir}/ ({})", subs.len()));
        }
    }
    items.sort();
    let extra = items.len().saturating_sub(WORKSPACE_LAYOUT_MAX_DISPLAY);
    items.truncate(WORKSPACE_LAYOUT_MAX_DISPLAY);
    if extra > 0 { items.push(format!("+{extra} more")); }
    format!("[Workspace layout ({count_lbl}): {}]", items.join(", "))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClarifyingQuestion { pub question: String, pub options: Vec<String>, pub multi_select: bool, pub note_prompt: String, pub clone_prediction: Option<String> }

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UserAnswer { pub selected: Vec<String>, pub custom: Option<String>, pub note: Option<String> }

impl UserAnswer {
    #[cfg(any(test, feature = "test-support"))]
    pub fn from_choice(choice: impl Into<String>, note: Option<String>) -> Self {
        Self { selected: vec![choice.into()], custom: None, note: note.filter(|n| !n.trim().is_empty()) }
    }
    pub fn formatted_response(&self) -> String {
        let mut parts = self.selected.clone();
        if let Some(c) = &self.custom && !c.trim().is_empty() { parts.push(c.trim().to_string()); }
        if parts.is_empty() { "(no selection)".into() } else { parts.join("; ") }
    }
    pub fn thinking_text<'a>(&'a self, fallback: &'a str) -> &'a str {
        self.note.as_deref().map(str::trim).filter(|s| !s.is_empty()).unwrap_or(fallback)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnSummary { pub turn_no: usize, pub question: String, pub response: String, pub note: Option<String>, #[serde(default, skip_serializing_if = "Vec::is_empty")] pub media_paths: Vec<String> }

#[derive(Debug, Serialize, Deserialize)]
struct AskQuestionArgs { question: String, #[serde(default)] options: Vec<String>, #[serde(default)] multi_select: bool, #[serde(default = "default_note_prompt")] note_prompt: String }

fn default_note_prompt() -> String { "Why does that feel better to you? (optional reasoning for <think>)".into() }

#[derive(Debug, Clone)]
pub struct PlanCommitOutcome { pub summary: String, pub probes: LoadedProbes }
pub struct DispatchedPlan { pub summary: String, pub probe_names: Vec<String>, pub waiters: Vec<ProbeReadyWaiter>, pub hub: Arc<ProbeHub> }
pub type PlanDispatchCallback = Arc<dyn Fn(DispatchedPlan) + Send + Sync>;

#[derive(Debug, Clone, Default)]
pub struct CompanionTurnOutcome {
    pub reply: Option<String>, pub question: Option<ClarifyingQuestion>, pub plan_committed: Option<PlanCommitOutcome>,
    pub fast_path_summary: Option<String>, pub dispatched_plan_summary: Option<String>,
}

pub const CLONE_TOOL_PREFIX: &str = "[AskQuestion#";
pub const USER_ANSWER_PREFIX: &str = "[AskQuestion -> User answer]: ";
pub const PLAN_TOOL_PREFIX: &str = "[ProbePlan]";
pub const SKIPPED_QUESTION_PREFIX: &str = "[User sent a new ";
pub const PENDING_WIRE_NOTE: &str = "[pending]";

struct CommitProbePlanArgs { upsert_probes: Vec<ProbePlanItem>, remove_probes: Vec<String>, summary: String }
impl CommitProbePlanArgs {
    fn from_wire_value(v: &serde_json::Value) -> Result<Self> {
        let obj = v.as_object().ok_or_else(|| anyhow!("commit_probe_plan args must be an object"))?;
        let summary = obj.get("summary").and_then(|x| x.as_str()).ok_or_else(|| anyhow!("missing summary"))?.to_string();
        let prohibitions: Vec<String> = obj.get("prohibitions").and_then(|x| x.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default();
        let raw_upserts = obj.get("upsert_probes").and_then(|x| x.as_array()).ok_or_else(|| anyhow!("missing upsert_probes"))?;
        let upsert_probes = raw_upserts.iter()
            .map(|it| ProbePlanItem::from_wire_value(it).map(|p| p.with_prohibitions(&prohibitions)).map_err(|es| anyhow!("{}", es.join("; "))))
            .collect::<Result<Vec<_>>>()?;
        let remove_probes = obj.get("remove_probes").and_then(|x| x.as_array()).map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default();
        Ok(Self { upsert_probes, remove_probes, summary })
    }
}

struct DispatchDirectArgs { summary: String, packet: DelegationPacket }
impl DispatchDirectArgs {
    fn from_wire_value(v: &serde_json::Value) -> Result<Self> {
        let packet = DelegationPacket::parse_and_validate_stage1(v).map_err(|es| anyhow!("{}", es.join("; ")))?;
        let summary = packet.mission.objective.clone();
        Ok(Self { summary, packet })
    }
}

struct ReviewDirectArgs { accept_update_probes: Vec<ProbePlanItem>, reject_feedback: Option<String>, abort_to_full_spec: bool }
impl ReviewDirectArgs {
    fn from_wire_value(v: &serde_json::Value) -> Result<Self> {
        let obj = v.as_object().ok_or_else(|| anyhow!("review_direct_executor_failures args must be an object"))?;
        let reason = obj.get("reason").and_then(|x| x.as_str()).map(str::trim).unwrap_or("").to_string();
        let accept_update_probes = obj.get("accept_update_probes").and_then(|x| x.as_array())
            .map(|a| a.iter().map(|it| probe_update_item_from_wire(it, &reason)).collect::<Result<Vec<_>>>()).transpose()?.unwrap_or_default();
        let reject_feedback = obj.get("reject_feedback").and_then(|x| x.as_str()).map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
        let abort_to_full_spec = obj.get("abort_to_full_spec").and_then(|x| x.as_bool()).unwrap_or(false);
        Ok(Self { accept_update_probes, reject_feedback, abort_to_full_spec })
    }
}

fn probe_update_item_from_wire(it: &serde_json::Value, reason: &str) -> Result<ProbePlanItem> {
    let probe_name = it.get("probe_name").and_then(|x| x.as_str()).map(str::trim).filter(|s| !s.is_empty()).ok_or_else(|| anyhow!("missing probe_name"))?.to_string();
    let stake = it.get("stake").and_then(|x| x.as_u64()).filter(|&n| (1..=10).contains(&n)).map(|n| n as u8).ok_or_else(|| anyhow!("invalid stake"))?;
    let objective = it.get("objective").and_then(|x| x.as_str()).map(str::trim).filter(|s| !s.is_empty()).ok_or_else(|| anyhow!("missing objective"))?.to_string();
    let requirements: Vec<String> = it.get("requirements").and_then(|x| x.as_array())
        .map(|arr| arr.iter().filter_map(|v| v.as_str().map(str::trim).filter(|s| !s.is_empty()).map(str::to_string)).collect())
        .filter(|v: &Vec<String>| !v.is_empty())
        .ok_or_else(|| anyhow!("missing requirements"))?;
    let packet = DelegationPacket {
        mission: crate::protocol::MissionSection { objective: objective.clone(), why: if reason.is_empty() { objective.clone() } else { reason.to_string() } },
        situation: Default::default(),
        boundaries: crate::protocol::BoundariesSection { requirements: requirements.clone(), prohibitions: Vec::new(), non_goals: Vec::new() },
        acceptance: crate::protocol::AcceptanceSection { expected_output: objective, done_when: requirements },
    };
    Ok(ProbePlanItem { probe_name, stake, packet })
}

fn unwrap_answer_body(raw: &str) -> String { parse_envelope(raw).map(|e| e.body).unwrap_or_else(|| raw.to_string()) }
fn is_user_answer_text(raw: &str) -> bool { unwrap_answer_body(raw).starts_with(USER_ANSWER_PREFIX) }

fn parse_object_args(raw_args: &str) -> std::result::Result<serde_json::Value, &'static str> {
    let v = extract_json_value(raw_args).map_err(|_| "Invalid JSON arguments.")?;
    if !v.is_object() {
        return Err("Tool arguments must be a JSON object.");
    }
    if v.get("_truncated_invalid_json").and_then(serde_json::Value::as_bool) == Some(true) {
        return Err("Invalid truncated JSON arguments.");
    }
    Ok(v)
}

fn close_other_function_calls(items: &[ResponseItem], keep_call_id: &str, reason: &str, tx: &mut Transcript) -> Result<()> {
    for item in items {
        if let ResponseItem::FunctionCall { call_id, name, .. } = item && call_id != keep_call_id {
            tx.push(ResponseItem::function_call_output(call_id, format!("Skipped `{name}`: {reason}")))?;
        }
    }
    Ok(())
}

pub(crate) fn find_pending_ask_call_id(history: &[ResponseItem]) -> Option<String> {
    let mut pending: Vec<String> = Vec::new();
    for item in history {
        match item {
            ResponseItem::FunctionCall { call_id, name, .. } if name == "ask_question" => {
                pending.push(call_id.clone());
            }
            ResponseItem::FunctionCallOutput { call_id, output } if output != PENDING_WIRE_NOTE => {
                pending.retain(|id| id != call_id);
            }
            ResponseItem::Message { role: MessageRole::User, content } if is_user_answer_text(content) => {
                pending.clear();
            }
            _ => {}
        }
    }
    pending.pop()
}

struct ThinkStripper {
    state: Arc<parking_lot::Mutex<(bool, String)>>,
    cb: TextDeltaCallback,
}
impl ThinkStripper {
    fn new(cb: TextDeltaCallback) -> Self { Self { state: Arc::new(parking_lot::Mutex::new((false, String::new()))), cb } }
    fn callback(&self) -> TextDeltaCallback {
        let (state, cb) = (Arc::clone(&self.state), Arc::clone(&self.cb));
        Arc::new(move |chunk: &str| {
            let mut guard = state.lock();
            let (in_think, pending) = &mut *guard;
            pending.push_str(chunk);
            loop {
                if *in_think {
                    if let Some(end) = pending.find("</think>") {
                        pending.drain(..end + "</think>".len());
                        *in_think = false;
                    } else {
                        let mut drain_to = pending.len().saturating_sub("</think>".len());
                        while drain_to > 0 && !pending.is_char_boundary(drain_to) { drain_to -= 1; }
                        if drain_to > 0 { pending.drain(..drain_to); }
                        break;
                    }
                } else if let Some(start) = pending.find("<think>") {
                    let visible: String = pending.drain(..start).collect();
                    if !visible.is_empty() { cb(&visible); }
                    pending.drain(..("<think>".len()));
                    *in_think = true;
                } else if pending.len() > "<think>".len() {
                    let mut cut = pending.len() - "<think>".len();
                    while cut > 0 && !pending.is_char_boundary(cut) { cut -= 1; }
                    if cut > 0 { let vis: String = pending.drain(..cut).collect(); cb(&vis); }
                    break;
                } else {
                    break;
                }
            }
        })
    }
    fn flush(&self) {
        let mut guard = self.state.lock();
        let (in_think, pending) = &mut *guard;
        if !*in_think && !pending.is_empty() {
            let tail = std::mem::take(pending);
            (self.cb)(&tail);
        } else {
            pending.clear();
        }
    }
}

/// Unified Mochi Companion: aligns with the user + User Clone, answers codebase questions via
/// persistent `ProjectFactAgent`, owns the living Probe plan, and runs strictly offline `bash`
/// solely for reading its full transcript and inspecting mandatory user inputs.
pub struct Companion {
    config: MochiConfig, llm: Arc<dyn LlmClient>, clone: Option<Arc<dyn CloneBackend>>, persona: String,
    transcript: Transcript, meter: ResourceMeter, context_limit: usize, compaction_ratio: f32, custom_compaction: bool,
    policy: SandboxPolicy, approver: Option<Arc<dyn PermissionApprover>>, turns_summarized: usize, ask_call_index: usize,
    pending_call_id: Option<String>, fact_agent: Option<ProjectFactAgent>, web: WebResearchManager, sched: ScheduleManager,
    ext: AgentExtensions, active_hub: Arc<ProbeHub>, fast_path_done: Option<String>, last_probe_snapshot: Option<BTreeMap<String, String>>,
    ingested_attachments: HashSet<PathBuf>, surfaced_attachments: HashSet<PathBuf>, context_gate: ContextGate,
    human_turns: Vec<String>, receipt: AgentReceipt, headless: bool,
}

impl Companion {
    pub fn new(config: MochiConfig, llm: Arc<dyn LlmClient>, clone: Option<Arc<dyn CloneBackend>>) -> Self {
        let sched = ScheduleManager::new(config.resolved_data_dir(), "companion", config.conversation_id.clone(), Some(config.workspace_dir.display().to_string()), true);
        let persona = load_persona(&config.persona_path);
        for d in [config.probes_dir(), config.project_scratchpad_dir(), config.conv_scratchpad_dir(), config.conv_assets_dir()] {
            let _ = fs::create_dir_all(d);
        }
        let tpath = config.companion_transcript_path();
        let full_log_str = Transcript::full_log_path_for(&tpath).to_string_lossy().into_owned();
        let sys = build_companion_sys(&config, &persona, false, Some(&full_log_str));
        let transcript = Transcript::load_or_new(sys.clone(), Some(tpath))
            .unwrap_or_else(|_| Transcript::new(sys, None).expect("in-memory transcript"))
            .with_reply_channel(ReplyChannel::CompanionInteractive);
        let init_limit = config.effective_context_budget(None);
        let mut meter = ResourceMeter::new(config.max_specifier_turns, init_limit);
        transcript.sync_meter(&mut meter);

        let mut policy = SandboxPolicy::from_config(&config)
            .with_workspace_readonly(true)
            .with_protected_probe_dir(config.probes_dir())
            .with_extensions_from_config(&config, false);
        policy.set_allow_network(false);
        if let Some(full) = transcript.full_log_path() { policy = policy.with_extra_readonly_paths([full.to_path_buf()]); }

        let tk = WebToolkit::new(UserSettings::data_dir(), config.web_search_port, config.web_search_url.clone());
        let web = WebResearchManager::new(Arc::clone(&llm), config.research_model.clone(), tk, Some(config.research_dir()))
            .with_config(config.clone())
            .with_session_prefix(config.session_id("web_research", "companion"))
            .with_max_steps(config.max_specifier_turns);
        let ext = AgentExtensions::load_for_config(&config, AgentRole::Companion);
        let mut surfaced_attachments = HashSet::new();
        let human_turns: Vec<String> = transcript.items.iter().filter_map(|it| match it {
            ResponseItem::Message { role: MessageRole::User, content } => {
                parse_envelope(content)
                    .filter(|env| Entity::parse_label(&env.from) == Some(Entity::User))
                    .map(|env| env.body)
            }
            ResponseItem::FunctionCallOutput { output, .. } => {
                let body = unwrap_answer_body(output);
                body.starts_with(USER_ANSWER_PREFIX).then_some(body)
            }
            _ => None,
        }).collect();
        for entry in fs::read_dir(config.conversation_dir.join("attachments")).into_iter().flatten().flatten() {
            let p = entry.path();
            let p_str = p.display().to_string();
            if p.is_file() && human_turns.iter().any(|t| t.contains(&p_str)) {
                surfaced_attachments.insert(p);
            }
        }
        let turns_summarized = transcript.items.iter().filter(|m| matches!(m, ResponseItem::FunctionCallOutput { output, .. } if is_user_answer_text(output))).count();
        let mut ask_call_index = transcript.items.iter().filter(|m| matches!(m, ResponseItem::FunctionCall { name, .. } if name == "ask_question")).count();
        if !ask_call_index.is_multiple_of(2) { ask_call_index += 1; }
        let pending_call_id = find_pending_ask_call_id(&transcript.items);

        Self {
            config, llm, clone, persona, transcript, meter, context_limit: init_limit, compaction_ratio: 0.75,
            custom_compaction: false, policy, approver: None, turns_summarized, ask_call_index,
            pending_call_id, fact_agent: None, web, sched, ext, active_hub: ProbeHub::new(), fast_path_done: None,
            last_probe_snapshot: None, ingested_attachments: HashSet::new(), surfaced_attachments,
            context_gate: ContextGate::new(GuardAgent::Companion), human_turns,
            receipt: AgentReceipt::default(), headless: false,
        }
    }

    fn refresh_system_prompt(&mut self) {
        let ch = if self.headless { ReplyChannel::RuntimeToolsOnly { recipient: Entity::Companion } } else { ReplyChannel::CompanionInteractive };
        self.transcript.set_reply_channel(ch);
        let full_str = self.transcript.full_log_path().map(|p| p.to_string_lossy().into_owned());
        let _ = self.transcript.set_instructions(build_companion_sys(&self.config, &self.persona, self.headless, full_str.as_deref()));
    }

    pub fn with_headless(mut self, headless: bool) -> Self { self.headless = headless; self.refresh_system_prompt(); self }
    pub fn with_approver(mut self, approver: Arc<dyn PermissionApprover>) -> Self { self.approver = Some(approver); self }
    pub fn with_compaction(mut self, context_limit: usize, compaction_ratio: f32) -> Self {
        self.context_limit = context_limit.max(64);
        self.compaction_ratio = compaction_ratio;
        self.custom_compaction = true;
        self.meter.context_limit = self.context_limit;
        self.meter.compaction_ratio = compaction_ratio;
        self
    }

    pub fn history(&self) -> &[ResponseItem] {
        if self.transcript.items.first().is_some_and(ResponseItem::is_developer) { &self.transcript.items[1..] } else { &self.transcript.items }
    }
    pub fn metas(&self) -> &[Option<ItemMeta>] {
        if self.transcript.items.first().is_some_and(ResponseItem::is_developer) && self.transcript.metas.len() > 1 { &self.transcript.metas[1..] } else { &self.transcript.metas }
    }
    pub fn ask_call_index(&self) -> usize { self.ask_call_index }
    pub fn self_prune_count(&self) -> usize { self.transcript.self_prune_count }
    pub fn probe_hub(&self) -> Arc<ProbeHub> { Arc::clone(&self.active_hub) }
    pub fn take_probe_hub(&mut self) -> Option<Arc<ProbeHub>> { self.active_hub.has_workers().then(|| Arc::clone(&self.active_hub)) }
    pub fn take_fast_path_summary(&mut self) -> Option<String> { self.fast_path_done.take() }
    pub fn has_active_requirement(&self) -> bool {
        self.transcript.items.iter().any(|it| matches!(it, ResponseItem::FunctionCall { name, .. } if matches!(name.as_str(), "commit_probe_plan" | "dispatch_direct_executor")))
            || LivingLedger::load(self.config.ledger_path()).is_ok_and(|l| !l.requirements.is_empty())
    }
    fn session_id(&self) -> String { self.config.session_id("companion", "main") }

    fn format_probe_inventory_delta(&mut self) -> String {
        let current = snapshot_probes_compact(&self.config.probes_dir(), &self.config.ledger_path());
        match &self.last_probe_snapshot {
            None => {
                self.last_probe_snapshot = Some(current.clone());
                if current.is_empty() { String::new() }
                else { format!("[Existing Probes ({}):\n{}]", current.len(), current.iter().map(|(k, v)| format!("- {k}: {v}")).collect::<Vec<_>>().join("\n")) }
            }
            Some(prev) => {
                let mut changes = Vec::new();
                for (name, desc) in &current {
                    match prev.get(name) {
                        None => changes.push(format!("+ {name}: {desc}")),
                        Some(old) if old != desc => changes.push(format!("~ {name}: {desc}")),
                        _ => {}
                    }
                }
                for name in prev.keys() { if !current.contains_key(name) { changes.push(format!("- {name} (removed)")); } }
                self.last_probe_snapshot = Some(current);
                if changes.is_empty() { String::new() } else { format!("[Probe changes since last turn:\n{}]", changes.join("\n")) }
            }
        }
    }

    fn persist_pending_note_if_unclosed(&mut self) {
        let Some(cid) = self.pending_call_id.clone() else { return };
        if !self.transcript.items.iter().any(|it| matches!(it, ResponseItem::FunctionCallOutput { call_id, .. } if call_id == &cid)) {
            let _ = self.transcript.push(ResponseItem::function_call_output(cid, PENDING_WIRE_NOTE));
        }
    }

    fn list_attachment_paths(&self) -> Vec<String> {
        let mut attached: Vec<String> = fs::read_dir(self.config.conversation_dir.join("attachments"))
            .into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.is_file()).map(|p| p.display().to_string()).collect();
        attached.sort();
        attached
    }

    fn take_new_attachment_paths(&mut self) -> Vec<String> {
        let mut paths: Vec<PathBuf> = fs::read_dir(self.config.conversation_dir.join("attachments"))
            .into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.is_file()).collect();
        paths.sort();
        paths.into_iter().filter(|p| self.surfaced_attachments.insert(p.clone())).map(|p| p.display().to_string()).collect()
    }

    fn is_clarifying_answer(entry: &str) -> bool {
        entry.starts_with("Q: ") || entry.starts_with(USER_ANSWER_PREFIX)
    }
    /// Returns the latest verbatim user request together with any follow-up clarifying Q&A from that turn.
    pub fn latest_user_request_block(&self) -> String {
        if self.human_turns.is_empty() { return String::new(); }
        let start = self.human_turns.iter().rposition(|t| !Self::is_clarifying_answer(t)).unwrap_or(0);
        self.human_turns[start..].join("\n\n")
    }
    fn format_verbatim_human_turns(&self) -> String {
        let joined = if self.human_turns.len() <= 1 { self.human_turns.first().cloned().unwrap_or_default() }
            else { self.human_turns.iter().enumerate().map(|(i, t)| format!("Turn {}:\n{t}", i + 1)).collect::<Vec<_>>().join("\n\n") };
        if joined.chars().count() <= 3_000 { joined } else { compact_middle_str(&joined, 3_000) }
    }
    fn build_guard_ctx(&self) -> GuardContext {
        let probes = snapshot_probes_compact(&self.config.probes_dir(), &self.config.ledger_path()).into_iter().map(|(k, v)| format!("{k}: {v}")).collect();
        GuardContext {
            latest_user_message: self.format_verbatim_human_turns(),
            active_probes: probes, available_attachments: self.list_attachment_paths(),
            full_transcript_path: self.transcript.full_log_path().map(|p| p.display().to_string()).unwrap_or_default(),
            receipt: Some(self.receipt.clone()), ..Default::default()
        }
    }

    async fn prepare_runtime<'a>(&mut self, ws: &'a Path) -> (String, Vec<ToolDefinition>, FreehandDriver<'a>) {
        let mut drv = FreehandDriver::new(ws, self.config.max_timeout_sec, self.context_limit, self.compaction_ratio, self.policy.clone(), self.approver.clone(), None);
        let model = self.config.companion_model.clone();
        drv.resolve_dynamic_context(&self.config, self.llm.as_ref(), &model, self.custom_compaction, &mut self.meter).await;
        self.context_limit = drv.context_limit;
        let instructions = self.ext.augment_for_bash(self.transcript.instructions().to_string()).await;
        (instructions, companion_tools(self.headless, self.config.web_research_enabled), drv)
    }

    fn sent_window_raw_tokens(&self, input: &[ResponseItem]) -> usize {
        let dev = self.transcript.items.first().filter(|i| i.is_developer()).map_or(0, ResponseItem::estimated_tokens);
        dev + input.iter().map(ResponseItem::estimated_tokens).sum::<usize>()
    }

    async fn check_ask_question(&self, gctx: &GuardContext, raw_args: &str) -> (bool, String) {
        match parse_object_args(raw_args) {
            Ok(v) => {
                let gv = guard_ask_question(&self.config, self.llm.as_ref(), gctx, &v).await;
                (gv.passed, gv.feedback)
            }
            Err(e) => (
                false,
                record_stage1_block(self.llm.as_ref(), GuardAgent::Companion, "ask_question", "invalid_json", format!("Blocked [invalid_json]: {e}"), "").feedback,
            ),
        }
    }

    async fn run_ask_project_fact(&mut self, gctx: &GuardContext, raw_args: &str) -> (bool, String) {
        let v = match parse_object_args(raw_args) {
            Ok(v) => v,
            Err(e) => return (false, record_stage1_block(self.llm.as_ref(), GuardAgent::Companion, "ask_project_fact", "invalid_json", format!("Blocked [invalid_json]: {e}"), "").feedback),
        };
        let gv = guard_ask_project_fact(&self.config, self.llm.as_ref(), gctx, &v).await;
        if !gv.passed { return (false, gv.feedback); }
        let Ok(pkt) = DelegationPacket::parse_and_validate_stage1_lookup(&v, true) else { return (false, "Invalid ask_project_fact packet.".into()); };
        let agent = self.fact_agent.get_or_insert_with(|| ProjectFactAgent::new(&self.config, Arc::clone(&self.llm)));
        let ans = Box::pin(agent.ask_packet(&pkt, Entity::Companion, now_unix_ms())).await.unwrap_or_else(|e| format!("Fact check unavailable: {e}"));
        let bounded = crate::tool_output::format_bounded_output(
            &ans, crate::tool_output::EXTERNAL_INLINE_LIMIT_BYTES, 4096, 4096, Some(&self.config.tool_outputs_dir()), "project_fact", 0,
        );
        (true, format!("{FACT_TOOL_PREFIX}{bounded}"))
    }

    async fn run_manage_extension(&mut self, gctx: &GuardContext, raw_args: &str, fallback_msg: &str) -> (bool, String) {
        let v = match parse_object_args(raw_args) {
            Ok(v) => v,
            Err(e) => return (false, record_stage1_block(self.llm.as_ref(), GuardAgent::Companion, "manage_extension", "invalid_json", format!("Blocked [invalid_json]: {e}"), "").feedback),
        };
        let gv = guard_manage_extension(&self.config, self.llm.as_ref(), gctx, &v).await;
        if !gv.passed { return (false, gv.feedback); }
        let Ok(pkt) = DelegationPacket::parse_and_validate_stage1_lookup(&v, true) else { return (false, "Invalid manage_extension packet.".into()); };
        let req_toml = pkt.to_toml_string().unwrap_or_else(|_| fallback_msg.trim().to_string());
        let out = Box::pin(crate::ext_maintainer::run_extension_request(&self.config, Arc::clone(&self.llm), &req_toml))
            .await.unwrap_or_else(|e| format!("Extension update failed: {e}"));
        let bounded = crate::tool_output::format_bounded_output(
            &out, crate::tool_output::EXTERNAL_INLINE_LIMIT_BYTES, 4096, 4096, Some(&self.config.tool_outputs_dir()), "manage_extension", 0,
        );
        (true, format!("{}{bounded}", crate::ext_maintainer::EXT_TOOL_PREFIX))
    }

    pub async fn run_headless_plan<F>(&mut self, task: &str, mut on_event: F) -> Result<(String, LoadedProbes)>
    where F: FnMut(PlanEvent) + Send {
        self.headless = true;
        self.refresh_system_prompt();
        let outcome = self.drive_turn(task, now_unix_ms(), None, None, &mut on_event).await?;
        if let Some(plan) = outcome.plan_committed { return Ok((plan.summary, plan.probes)); }
        reconcile_ledger_locked(&self.config);
        let (pdir2, cdir2, sandbox) = (self.config.probes_dir(), self.config.cache_dir.join("probe_bins"), self.config.sandbox_enabled);
        let probes = tokio::task::spawn_blocking(move || discover_probes_in_dir_caged(&pdir2, &cdir2, sandbox)).await.context("discover probes panicked")??;
        let summary = outcome.fast_path_summary.or(outcome.reply).unwrap_or_else(|| "Probe plan complete.".into());
        on_event(PlanEvent::Finished { summary: summary.clone(), probes_found: probes.len() });
        Ok((summary, probes))
    }

    pub async fn handle_user_message(&mut self, user_message: &str, on_delta: Option<TextDeltaCallback>, on_plan: Option<PlanDispatchCallback>) -> Result<CompanionTurnOutcome> {
        self.handle_user_message_at(user_message, now_unix_ms(), on_delta, on_plan).await
    }

    pub async fn handle_user_message_at(&mut self, user_message: &str, sent_ms: u64, on_delta: Option<TextDeltaCallback>, on_plan: Option<PlanDispatchCallback>) -> Result<CompanionTurnOutcome> {
        let mut noop = |_: PlanEvent| {};
        self.drive_turn(user_message, sent_ms, on_delta, on_plan, &mut noop).await
    }

    #[allow(clippy::too_many_arguments)]
    async fn drive_turn(&mut self, user_message: &str, sent_ms: u64, on_delta: Option<TextDeltaCallback>, on_plan: Option<PlanDispatchCallback>, on_event: &mut (dyn FnMut(PlanEvent) + Send)) -> Result<CompanionTurnOutcome> {
        let model = self.config.companion_model.clone();
        validate_model_id(&model)?;
        self.persist_pending_note_if_unclosed();
        let _ = self.sched.notify_event("user");
        for fired in self.sched.drain_fired() { self.transcript.push_runtime_notice(EnvelopeEvent::ScheduleFired, &fired.format_message(), None)?; }

        let probe_delta = self.format_probe_inventory_delta();
        let is_first_turn = self.transcript.items.len() <= 2;
        let ws_layout = if is_first_turn {
            let ws_for_scan = self.config.workspace_dir.clone();
            tokio::task::spawn_blocking(move || format_workspace_layout(&ws_for_scan)).await.unwrap_or_default()
        } else {
            String::new()
        };
        let ext_hints = if is_first_turn { self.ext.task_hints(user_message) } else { String::new() };
        let new_attachments = self.take_new_attachment_paths();
        let mut msg_body = user_message.to_string();
        if !new_attachments.is_empty() { msg_body.push_str(&format!("\n[Attached with this message: {}]", new_attachments.join(", "))); }
        let delta_parts: Vec<&str> = [ws_layout.as_str(), probe_delta.as_str(), ext_hints.as_str()].into_iter().filter(|s| !s.trim().is_empty()).collect();
        let delta_note = (!delta_parts.is_empty()).then(|| delta_parts.join("\n"));
        if !user_message.trim().is_empty() { self.human_turns.push(user_message.trim().to_string()); }
        let attachments_snap = self.list_attachment_paths();
        system_log::emit(self.config.project_id.as_deref(), self.config.conversation_id.as_deref(), SystemEventKind::UserMessage {
            channel: if self.headless { "headless" } else { "chat" }.into(), chars: user_message.len(), attachments: attachments_snap.len(),
        });
        self.transcript.sync_meter(&mut self.meter);
        self.transcript.push_envelope(Entity::User, EnvelopeEvent::UserMessage, &msg_body, EnvelopeMeta { delta_note, meter: Some(self.meter.format()), ..Default::default() }, sent_ms)?;

        let sid = self.session_id();
        let ws_dir = self.config.workspace_dir.clone();
        let (instructions, tools, drv) = self.prepare_runtime(&ws_dir).await;
        let max_steps = effective_step_limit(self.config.max_specifier_turns);
        let (mut fast_sess, mut author_failures, mut parse_errs, mut outcome, mut breaker) = (None::<FastPathSession>, 0usize, 0usize, CompanionTurnOutcome::default(), RejectedCallBreaker::default());

        let spill_dir = self.config.tool_outputs_dir();
        for step in 1..=max_steps {
            for n in self.web.drain_completed() {
                let _ = self.sched.notify_event("web_research");
                push_web_notification(&mut self.transcript, &n, "", Some(&spill_dir))?;
            }
            for fired in self.sched.drain_fired() {
                self.transcript.push_runtime_notice(EnvelopeEvent::ScheduleFired, &fired.format_message(), None)?;
            }

            self.meter.turn = step;
            let (pruned, compacted) = drv.maybe_gc_or_compact_for(&mut self.transcript, &self.meter, self.llm.as_ref(), "companion", &sid)?;
            if let Some(p) = pruned { on_event(PlanEvent::SelfPruned { turn: step, before_tokens: p.before_tokens, after_tokens: p.after_tokens }); }
            if let Some(c) = compacted {
                self.context_gate.reset_after_compaction();
                on_event(PlanEvent::Compacted { count: c });
            }
            self.transcript.sync_meter(&mut self.meter);
            self.context_gate.before_llm_turn(&mut self.transcript, &mut self.meter)?;
            on_event(PlanEvent::TurnStarted { turn: step, meter: self.meter.format() });

            let input = self.build_input_window(&instructions, self.context_limit);
            let pre_raw_est = self.sent_window_raw_tokens(&input);
            let mut req = ResponseRequest::new(&model, &input).with_instructions(&instructions).with_tools(&tools, ToolChoice::Auto).with_session_id(&sid);
            let stripper = on_delta.as_ref().map(|cb| ThinkStripper::new(Arc::clone(cb)));
            if let Some(s) = &stripper { req = req.with_on_text_delta(s.callback()); }
            let resp = self.llm.respond(req).await?;
            if let Some(s) = &stripper { s.flush(); }
            self.meter.record_api_usage(pre_raw_est, resp.input_tokens);
            self.meter.add_cost(resp.cost_usd);
            self.meter.add_cached_tokens(resp.cached_tokens);
            let eff_model = resp.effective_model(&model);
            let (out_items, calls) = normalize_tool_calls(&resp);
            let truncated_calls = resp.incomplete_reason.is_some()
                && (calls.is_empty() || calls.iter().any(|(_, _, a)| a.contains("\"_truncated_invalid_json\"")));
            if truncated_calls {
                parse_errs += 1;
                if parse_errs > 5 {
                    return Err(anyhow!("Companion exceeded truncated/empty response retry limit"));
                }
                self.transcript.sync_meter(&mut self.meter);
                let hint = if self.headless {
                    "Previous response was truncated mid-output; keep reasoning concise and call `commit_probe_plan` (or `dispatch_direct_executor`)."
                } else {
                    "Previous response was truncated mid-output; keep reasoning concise and emit your valid tool call or concise reply now."
                };
                self.transcript.push_runtime_notice(EnvelopeEvent::RuntimeNotice, hint, Some(self.meter.format()))?;
                continue;
            }

            if calls.is_empty() {
                if self.web.active_count() > 0 && let Some(n) = sleep_until_next_result(&mut self.web).await {
                    let _ = self.sched.notify_event("web_research");
                    push_web_notification(&mut self.transcript, &n, "", Some(&spill_dir))?;
                    continue;
                }
                if self.headless {
                    parse_errs += 1;
                    if parse_errs > 5 {
                        return Err(anyhow!("Companion exceeded empty/no-tool-call retry limit in headless mode"));
                    }
                    if !out_items.is_empty() {
                        self.transcript.extend_assistant_output(out_items, "companion", &eff_model)?;
                        self.transcript.sync_meter(&mut self.meter);
                    }
                    self.transcript.push_runtime_notice(EnvelopeEvent::RuntimeNotice, "Call `commit_probe_plan` (or `dispatch_direct_executor`).", Some(self.meter.format()))?;
                    continue;
                }
                let cleaned = strip_think_tags(&resp.output_text()).trim().to_string();
                let reply = if !cleaned.is_empty() { Some(cleaned) }
                    else if outcome.plan_committed.is_some() || outcome.dispatched_plan_summary.is_some() || outcome.fast_path_summary.is_some() { Some("Got it — builders are on it.".into()) }
                    else { None };
                if let Some(r) = &reply {
                    self.transcript.extend_assistant_output(vec![ResponseItem::assistant(r)], "companion", &eff_model)?;
                    self.transcript.sync_meter(&mut self.meter);
                }
                outcome.reply = reply;
                return Ok(outcome);
            }
            parse_errs = 0;

            let (ask_calls, mut non_ask): (Vec<_>, Vec<_>) = if self.headless {
                (Vec::new(), calls)
            } else {
                calls.into_iter().partition(|(_, n, _)| n == "ask_question")
            };
            non_ask.sort_by_key(|(_, n, _)| if n == "mark_prunable" { 0u8 } else { 1u8 });
            let ask_call = ask_calls.first().cloned();
            let extra_asks: Vec<(String, String, String)> = ask_calls.into_iter().skip(1).collect();

            if non_ask.is_empty() && extra_asks.is_empty() && let Some((ask_cid, _, ask_raw)) = &ask_call {
                let gctx = self.build_guard_ctx();
                let (passed, feedback) = self.check_ask_question(&gctx, ask_raw).await;
                if !passed {
                    self.transcript.extend_assistant_output(out_items, "companion", &eff_model)?;
                    self.transcript.sync_meter(&mut self.meter);
                    self.transcript.push(ResponseItem::function_call_output(ask_cid, format!("{feedback}\n{}", self.meter.format())))?;
                    let mut ask_redir = None;
                    if let Some(msg) = breaker.track_rejection("ask_question", ask_raw, &mut ask_redir) {
                        return Err(anyhow!("Companion {msg}"));
                    }
                    flush_breaker_redirect(ask_redir, &mut self.transcript, &mut self.meter)?;
                    continue;
                }
                breaker.record_progress();
                if !self.ask_call_index.is_multiple_of(2) { self.ask_call_index += 1; }
                let even_idx = self.ask_call_index;
                let (call_id1, parsed_draft, out_items1) = decode_ask_response(&resp).unwrap_or_else(|| (ask_cid.clone(), parse_ask_args(ask_raw), out_items));
                outcome.question = Some(self.complete_ask_question_two_beat(call_id1, parsed_draft, out_items1, even_idx, &instructions, &tools, self.context_limit, &sid).await?);
                return Ok(outcome);
            }

            self.transcript.extend_assistant_output(out_items, "companion", &eff_model)?;
            self.transcript.sync_meter(&mut self.meter);
            close_skipped_calls(&extra_asks, "only one ask_question may be active at a time", &mut self.transcript)?;
            let close_pending = |rem_non_ask: &[(String, String, String)], ask: Option<&(String, String, String)>, reason: &str, tx: &mut Transcript| -> Result<()> {
                close_skipped_calls(rem_non_ask, reason, tx)?;
                if let Some(a) = ask { close_skipped_calls(std::slice::from_ref(a), reason, tx)?; }
                Ok(())
            };
            let reject_call = |tx: &mut Transcript, meter: &mut ResourceMeter, brk: &mut RejectedCallBreaker,
                               redir: &mut Option<String>, cid: &str, name: &str, raw_args: &str, msg: &str,
                               rem_non_ask: &[(String, String, String)], ask: Option<&(String, String, String)>| -> Result<Option<String>> {
                tx.sync_meter(meter);
                tx.push(ResponseItem::function_call_output(cid, format!("{msg}\n{}", meter.format())))?;
                if let Some(abort_msg) = brk.track_rejection(name, raw_args, redir) {
                    close_pending(rem_non_ask, ask, &abort_msg, tx)?;
                    return Ok(Some(abort_msg));
                }
                Ok(None)
            };
            let only_async = non_ask.iter().all(|(_, n, _)| is_web_research_tool(n) || is_schedule_tool(n));
            let (mut async_dispatched, mut idx, mut pending_redirect) = (false, 0usize, None::<String>);
            let budget = self.meter.format();
            while idx < non_ask.len() {
                let gctx = self.build_guard_ctx();
                if non_ask[idx].1 == "bash" {
                    let col = match collect_bash_batch(&non_ask, &mut idx, self.llm.as_ref(), None, Some(&self.context_gate), &mut breaker, &mut pending_redirect, &mut self.transcript, &mut self.meter, &budget) {
                        Ok(c) => c,
                        Err(e) => { let _ = close_pending(&non_ask[idx..], ask_call.as_ref(), &format!("aborted on error: {e}"), &mut self.transcript); return Err(e); }
                    };
                    if let Some(msg) = col.aborted { close_pending(&non_ask[idx..], ask_call.as_ref(), &msg, &mut self.transcript)?; return Err(anyhow!("Companion {msg}")); }
                    if !col.batch.is_empty() {
                        let res = drv.exec_guarded_bash_batch(GuardAgent::Companion, &self.config, self.llm.as_ref(), &gctx, &mut self.receipt, &col.batch).await;
                        match record_bash_batch_results(col.batch, col.raw_args, res, None, &mut breaker, &mut pending_redirect, &mut self.transcript, &mut self.meter, &budget, |_, r, o| {
                            if let Some(rr) = r { on_event(PlanEvent::BashExecuted { command: rr.command.clone(), exit_code: rr.exit_code, timed_out: rr.timed_out }); }
                            o
                        }) {
                            Ok(Some(msg)) => { close_pending(&non_ask[idx..], ask_call.as_ref(), &msg, &mut self.transcript)?; return Err(anyhow!("Companion {msg}")); }
                            Ok(None) => {}
                            Err(e) => { let _ = close_pending(&non_ask[idx..], ask_call.as_ref(), &format!("aborted on error: {e}"), &mut self.transcript); return Err(e); }
                        }
                    }
                    continue;
                }
                let (cid, name, raw_args) = &non_ask[idx];
                idx += 1;
                match dispatch_common_tool(
                    GuardAgent::Companion, &self.config, self.llm.as_ref(), &gctx, cid, name, raw_args,
                    None, Some(&mut self.context_gate), &mut breaker, &mut pending_redirect,
                    Some(&mut self.web), Some(&mut self.sched), &mut self.transcript, &mut self.meter,
                ).await {
                    Ok(CommonToolOutcome::Aborted(msg)) => { close_pending(&non_ask[idx..], ask_call.as_ref(), &msg, &mut self.transcript)?; return Err(anyhow!("Companion {msg}")); }
                    Ok(CommonToolOutcome::Handled { async_dispatched: d }) => { async_dispatched |= d; continue; }
                    Ok(CommonToolOutcome::NotHandled) => {}
                    Err(e) => { let _ = close_pending(&non_ask[idx..], ask_call.as_ref(), &format!("aborted on error: {e}"), &mut self.transcript); return Err(e); }
                }
                match name.as_str() {
                    "ask_project_fact" => {
                        let (ok, ans) = self.run_ask_project_fact(&gctx, raw_args).await;
                        if ok {
                            breaker.record_progress();
                            self.transcript.sync_meter(&mut self.meter);
                            self.transcript.push_tagged_tool_output(cid, &ans, Some(&self.meter))?;
                        } else if let Some(msg) = reject_call(&mut self.transcript, &mut self.meter, &mut breaker, &mut pending_redirect, cid, name, raw_args, &ans, &non_ask[idx..], ask_call.as_ref())? {
                            return Err(anyhow!("Companion {msg}"));
                        }
                    }
                    "manage_extension" => {
                        let (ok, out) = self.run_manage_extension(&gctx, raw_args, user_message).await;
                        if ok {
                            breaker.record_progress();
                            self.transcript.sync_meter(&mut self.meter);
                            self.transcript.push(ResponseItem::function_call_output(cid, format!("{out}\n{}", self.meter.format())))?;
                        } else if let Some(msg) = reject_call(&mut self.transcript, &mut self.meter, &mut breaker, &mut pending_redirect, cid, name, raw_args, &out, &non_ask[idx..], ask_call.as_ref())? {
                            return Err(anyhow!("Companion {msg}"));
                        }
                    }
                    "dispatch_direct_executor" => {
                        let v = match parse_object_args(raw_args) {
                            Ok(v) => v,
                            Err(e) => {
                                let fb = record_stage1_block(self.llm.as_ref(), GuardAgent::Companion, name, "invalid_json", format!("Blocked [invalid_json]: {e}"), "").feedback;
                                if let Some(msg) = reject_call(&mut self.transcript, &mut self.meter, &mut breaker, &mut pending_redirect, cid, name, raw_args, &fb, &non_ask[idx..], ask_call.as_ref())? {
                                    return Err(anyhow!("Companion {msg}"));
                                }
                                continue;
                            }
                        };
                        let existing_n = snapshot_probes_compact(&self.config.probes_dir(), &self.config.ledger_path()).len();
                        let gv = guard_dispatch_direct_executor(&self.config, self.llm.as_ref(), &gctx, existing_n, &v).await;
                        if !gv.passed {
                            if let Some(msg) = reject_call(&mut self.transcript, &mut self.meter, &mut breaker, &mut pending_redirect, cid, name, raw_args, &gv.feedback, &non_ask[idx..], ask_call.as_ref())? {
                                return Err(anyhow!("Companion {msg}"));
                            }
                            continue;
                        }
                        let Ok(args) = DispatchDirectArgs::from_wire_value(&v) else {
                            if let Some(msg) = reject_call(&mut self.transcript, &mut self.meter, &mut breaker, &mut pending_redirect, cid, name, raw_args, "Invalid tool args for dispatch_direct_executor.", &non_ask[idx..], ask_call.as_ref())? {
                                return Err(anyhow!("Companion {msg}"));
                            }
                            continue;
                        };
                        on_event(PlanEvent::FastPathStarted { summary: args.summary.clone() });
                        let user_req = self.latest_user_request_block();
                        match FastPathSession::start(self.config.clone(), Arc::clone(&self.llm), self.approver.clone(), &args.packet, user_req).await {
                            Ok((_s, FastPathOutcome::CleanPass { summary: es, probes })) => {
                                breaker.record_progress();
                                let msg = format!("FAST PATH COMPLETE (0 regressions): {} ({es})", args.summary);
                                if self.record_fast_path_pass(cid, msg, probes, &mut outcome, on_event)? {
                                    close_pending(&non_ask[idx..], ask_call.as_ref(), "fast-path completed", &mut self.transcript)?;
                                    return Ok(outcome);
                                }
                            }
                            Ok((s, FastPathOutcome::Regressions { blackbox_report, failing_probes })) => {
                                breaker.record_progress();
                                on_event(PlanEvent::FastPathReviewing { failing_count: failing_probes.len().max(1) });
                                fast_sess = Some(s);
                                self.transcript.sync_meter(&mut self.meter);
                                self.transcript.push(ResponseItem::function_call_output(cid, format!("{blackbox_report}\n{}", self.meter.format())))?;
                            }
                            Err(e) => {
                                let err_msg = format!("FAST PATH UNAVAILABLE: {e}\nUse `commit_probe_plan` instead.");
                                if let Some(msg) = reject_call(&mut self.transcript, &mut self.meter, &mut breaker, &mut pending_redirect, cid, name, raw_args, &err_msg, &non_ask[idx..], ask_call.as_ref())? {
                                    return Err(anyhow!("Companion {msg}"));
                                }
                            }
                        }
                    }
                    "review_direct_executor_failures" => {
                        let v = match parse_object_args(raw_args) {
                            Ok(v) => v,
                            Err(e) => {
                                let fb = record_stage1_block(self.llm.as_ref(), GuardAgent::Companion, name, "invalid_json", format!("Blocked [invalid_json]: {e}"), "").feedback;
                                if let Some(msg) = reject_call(&mut self.transcript, &mut self.meter, &mut breaker, &mut pending_redirect, cid, name, raw_args, &fb, &non_ask[idx..], ask_call.as_ref())? {
                                    return Err(anyhow!("Companion {msg}"));
                                }
                                continue;
                            }
                        };
                        let gv = guard_review_direct_failures(&self.config, self.llm.as_ref(), &gctx, &v).await;
                        if !gv.passed {
                            if let Some(msg) = reject_call(&mut self.transcript, &mut self.meter, &mut breaker, &mut pending_redirect, cid, name, raw_args, &gv.feedback, &non_ask[idx..], ask_call.as_ref())? {
                                return Err(anyhow!("Companion {msg}"));
                            }
                            continue;
                        }
                        let Ok(args) = ReviewDirectArgs::from_wire_value(&v) else {
                            if let Some(msg) = reject_call(&mut self.transcript, &mut self.meter, &mut breaker, &mut pending_redirect, cid, name, raw_args, "Invalid tool args for review_direct_executor_failures.", &non_ask[idx..], ask_call.as_ref())? {
                                return Err(anyhow!("Companion {msg}"));
                            }
                            continue;
                        };
                        if args.abort_to_full_spec {
                            breaker.record_progress();
                            fast_sess = None;
                            self.transcript.sync_meter(&mut self.meter);
                            self.transcript.push(ResponseItem::function_call_output(cid, format!("Fast-path branch discarded. Call `commit_probe_plan`.\n{}", self.meter.format())))?;
                            continue;
                        }
                        let Some(fs_sess) = fast_sess.as_mut() else {
                            if let Some(msg) = reject_call(&mut self.transcript, &mut self.meter, &mut breaker, &mut pending_redirect, cid, name, raw_args, "No active fast-path session; call `dispatch_direct_executor` or `commit_probe_plan`.", &non_ask[idx..], ask_call.as_ref())? {
                                return Err(anyhow!("Companion {msg}"));
                            }
                            continue;
                        };
                        match fs_sess.apply_review(args.accept_update_probes, args.reject_feedback.as_deref()).await {
                            Ok(FastPathOutcome::CleanPass { summary: es, probes }) => {
                                breaker.record_progress();
                                drop(fast_sess.take());
                                if self.record_fast_path_pass(cid, format!("FAST PATH COMPLETE after review (0 regressions): {es}"), probes, &mut outcome, on_event)? {
                                    close_pending(&non_ask[idx..], ask_call.as_ref(), "fast-path review completed", &mut self.transcript)?;
                                    return Ok(outcome);
                                }
                            }
                            Ok(FastPathOutcome::Regressions { blackbox_report, .. }) => {
                                breaker.record_progress();
                                self.transcript.sync_meter(&mut self.meter);
                                self.transcript.push(ResponseItem::function_call_output(cid, format!("{blackbox_report}\n{}", self.meter.format())))?;
                            }
                            Err(e) => {
                                fast_sess = None;
                                let err_msg = format!("FAST PATH REVIEW ERROR (branch discarded): {e}\nFall back to `commit_probe_plan`.");
                                if let Some(msg) = reject_call(&mut self.transcript, &mut self.meter, &mut breaker, &mut pending_redirect, cid, name, raw_args, &err_msg, &non_ask[idx..], ask_call.as_ref())? {
                                    return Err(anyhow!("Companion {msg}"));
                                }
                            }
                        }
                    }
                    "commit_probe_plan" => {
                        let v = match parse_object_args(raw_args) {
                            Ok(v) => v,
                            Err(e) => {
                                let fb = record_stage1_block(self.llm.as_ref(), GuardAgent::Companion, name, "invalid_json", format!("Blocked [invalid_json]: {e}"), "").feedback;
                                if let Some(msg) = reject_call(&mut self.transcript, &mut self.meter, &mut breaker, &mut pending_redirect, cid, name, raw_args, &fb, &non_ask[idx..], ask_call.as_ref())? {
                                    return Err(anyhow!("Companion {msg}"));
                                }
                                continue;
                            }
                        };
                        let gv = guard_commit_probe_plan(&self.config, self.llm.as_ref(), &gctx, &v).await;
                        if !gv.passed {
                            if let Some(msg) = reject_call(&mut self.transcript, &mut self.meter, &mut breaker, &mut pending_redirect, cid, name, raw_args, &gv.feedback, &non_ask[idx..], ask_call.as_ref())? {
                                return Err(anyhow!("Companion {msg}"));
                            }
                            continue;
                        }
                        let Ok(args) = CommitProbePlanArgs::from_wire_value(&v) else {
                            if let Some(msg) = reject_call(&mut self.transcript, &mut self.meter, &mut breaker, &mut pending_redirect, cid, name, raw_args, "Invalid tool args for commit_probe_plan.", &non_ask[idx..], ask_call.as_ref())? {
                                return Err(anyhow!("Companion {msg}"));
                            }
                            continue;
                        };
                        fast_sess = None;
                        let user_req = self.latest_user_request_block();
                        if args.upsert_probes.is_empty() {
                            let _ = self.active_hub.apply_plan(self.config.clone(), Arc::clone(&self.llm), Vec::new(), &args.remove_probes, user_req);
                            let (fb, ok, existing) = match validate_probes_dir(&self.config, step == max_steps, on_event).await {
                                Ok(r) => r,
                                Err(e) => { let _ = close_pending(&non_ask[idx..], ask_call.as_ref(), &format!("aborted on error: {e}"), &mut self.transcript); return Err(e); }
                            };
                            if ok {
                                breaker.record_progress();
                                self.transcript.sync_meter(&mut self.meter);
                                self.transcript.push(ResponseItem::function_call_output(cid, format!("{PLAN_TOOL_PREFIX} {fb}\n{}", self.meter.format())))?;
                                let probes = existing.unwrap_or_default();
                                let count = probes.len();
                                outcome.plan_committed = Some(PlanCommitOutcome { summary: args.summary.clone(), probes });
                                if self.headless {
                                    on_event(PlanEvent::Finished { summary: args.summary, probes_found: count });
                                    close_pending(&non_ask[idx..], ask_call.as_ref(), "probe plan committed", &mut self.transcript)?;
                                    return Ok(outcome);
                                }
                            } else {
                                let out_msg = format!("{PLAN_TOOL_PREFIX} {fb}");
                                if let Some(msg) = reject_call(&mut self.transcript, &mut self.meter, &mut breaker, &mut pending_redirect, cid, name, raw_args, &out_msg, &non_ask[idx..], ask_call.as_ref())? {
                                    return Err(anyhow!("Companion {msg}"));
                                }
                            }
                            continue;
                        }
                        let planned_names: Vec<String> = args.upsert_probes.iter().map(|p| p.probe_name.clone()).collect();
                        on_event(PlanEvent::HardeningStarted { probes: planned_names.clone() });
                        let waiters = self.active_hub.apply_plan(self.config.clone(), Arc::clone(&self.llm), args.upsert_probes, &args.remove_probes, user_req);
                        if let Some(cb) = &on_plan {
                            breaker.record_progress();
                            let n = planned_names.len();
                            cb(DispatchedPlan { summary: args.summary.clone(), probe_names: planned_names, waiters, hub: Arc::clone(&self.active_hub) });
                            outcome.dispatched_plan_summary = Some(args.summary);
                            self.transcript.sync_meter(&mut self.meter);
                            self.transcript.push(ResponseItem::function_call_output(cid, format!("{PLAN_TOOL_PREFIX} ok ({n} Specifier-Exploiter loop(s) dispatched){}", gv.advisory_suffix())))?;
                            continue;
                        }
                        match ProbeHub::wait_ready(waiters).await {
                            Ok(authored) => {
                                breaker.record_progress();
                                reconcile_ledger_locked(&self.config);
                                let (p2, c2, sandbox) = (self.config.probes_dir(), self.config.cache_dir.join("probe_bins"), self.config.sandbox_enabled);
                                let all = tokio::task::spawn_blocking(move || discover_probes_in_dir_caged(&p2, &c2, sandbox)).await.ok().and_then(Result::ok).unwrap_or(authored);
                                self.last_probe_snapshot = Some(snapshot_probes_compact(&self.config.probes_dir(), &self.config.ledger_path()));
                                let count = all.len();
                                self.transcript.sync_meter(&mut self.meter);
                                self.transcript.push(ResponseItem::function_call_output(cid, format!("{PLAN_TOOL_PREFIX} ok ({count} Probe(s) compiled; Specifier-Exploiter loop active)\n{}", self.meter.format())))?;
                                outcome.plan_committed = Some(PlanCommitOutcome { summary: args.summary.clone(), probes: all });
                                if self.headless {
                                    on_event(PlanEvent::Finished { summary: args.summary, probes_found: count });
                                    close_pending(&non_ask[idx..], ask_call.as_ref(), "probe plan committed", &mut self.transcript)?;
                                    return Ok(outcome);
                                }
                            }
                            Err(e) => {
                                author_failures += 1;
                                on_event(PlanEvent::ValidationFailed { errors: vec![e.to_string()] });
                                if author_failures >= MAX_PROBE_AUTHOR_RETRIES {
                                    let msg = format!("PROBE AUTHORING FAILED after {author_failures} attempts: {e}");
                                    self.transcript.sync_meter(&mut self.meter);
                                    self.transcript.push(ResponseItem::function_call_output(cid, format!("{msg}\n{}", self.meter.format())))?;
                                    close_pending(&non_ask[idx..], ask_call.as_ref(), &msg, &mut self.transcript)?;
                                    return Err(anyhow!(msg));
                                }
                                let err_msg = format!("PROBE AUTHORING FAILED (attempt {author_failures}/{MAX_PROBE_AUTHOR_RETRIES}): {e}\nFix the plan and call `commit_probe_plan` again.");
                                if let Some(msg) = reject_call(&mut self.transcript, &mut self.meter, &mut breaker, &mut pending_redirect, cid, name, raw_args, &err_msg, &non_ask[idx..], ask_call.as_ref())? {
                                    return Err(anyhow!("Companion {msg}"));
                                }
                            }
                        }
                    }
                    other => {
                        let unknown_msg = format!("Unknown tool `{other}`.");
                        if let Some(msg) = reject_call(&mut self.transcript, &mut self.meter, &mut breaker, &mut pending_redirect, cid, other, raw_args, &unknown_msg, &non_ask[idx..], ask_call.as_ref())? {
                            return Err(anyhow!("Companion {msg}"));
                        }
                    }
                }
            }
            flush_breaker_redirect(pending_redirect, &mut self.transcript, &mut self.meter)?;

            if let Some((ask_cid, _, ask_raw)) = ask_call {
                let gctx = self.build_guard_ctx();
                let (passed, feedback) = self.check_ask_question(&gctx, &ask_raw).await;
                if !passed {
                    self.transcript.sync_meter(&mut self.meter);
                    self.transcript.push(ResponseItem::function_call_output(ask_cid, format!("{feedback}\n{}", self.meter.format())))?;
                    let mut ask_redir = None;
                    if let Some(msg) = breaker.track_rejection("ask_question", &ask_raw, &mut ask_redir) {
                        return Err(anyhow!("Companion {msg}"));
                    }
                    flush_breaker_redirect(ask_redir, &mut self.transcript, &mut self.meter)?;
                    continue;
                }
                breaker.record_progress();
                if !self.ask_call_index.is_multiple_of(2) { self.ask_call_index += 1; }
                let even_idx = self.ask_call_index;
                outcome.question = Some(self.complete_ask_question_two_beat(ask_cid, parse_ask_args(&ask_raw), Vec::new(), even_idx, &instructions, &tools, self.context_limit, &sid).await?);
                return Ok(outcome);
            }
            if only_async && async_dispatched && self.web.active_count() > 0 && let Some(n) = sleep_until_next_result(&mut self.web).await {
                let _ = self.sched.notify_event("web_research");
                push_web_notification(&mut self.transcript, &n, "", Some(&spill_dir))?;
            }
        }

        if !self.headless {
            let fallback = if outcome.plan_committed.is_some() || outcome.dispatched_plan_summary.is_some() {
                "Got it — builders are on it.".to_string()
            } else {
                "I finished checking that—let me know what you'd like to do next.".to_string()
            };
            self.transcript.extend_assistant_output(vec![ResponseItem::assistant(&fallback)], "companion", &model)?;
            self.transcript.sync_meter(&mut self.meter);
            outcome.reply = Some(fallback);
        }
        Ok(outcome)
    }

    fn record_fast_path_pass(
        &mut self, cid: &str, msg: String, probes: LoadedProbes, outcome: &mut CompanionTurnOutcome,
        on_event: &mut (dyn FnMut(PlanEvent) + Send),
    ) -> Result<bool> {
        let count = probes.len();
        self.fast_path_done = Some(msg.clone());
        self.transcript.sync_meter(&mut self.meter);
        self.transcript.push(ResponseItem::function_call_output(cid, format!("{PLAN_TOOL_PREFIX} {msg}\n{}", self.meter.format())))?;
        outcome.fast_path_summary = Some(msg.clone());
        outcome.plan_committed = Some(PlanCommitOutcome { summary: msg.clone(), probes });
        if self.headless { on_event(PlanEvent::Finished { summary: msg, probes_found: count }); return Ok(true); }
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    async fn complete_ask_question_two_beat(
        &mut self, call_id1: String, parsed_draft: AskQuestionArgs, out_items1: Vec<ResponseItem>,
        even_idx: usize, instructions: &str, tools: &[ToolDefinition], budget: usize, sid: &str,
    ) -> Result<ClarifyingQuestion> {
        let clone_prediction = if let Some(clone) = &self.clone {
            let sys = format!("Answer in 1st person as the user based on their standing preferences.{}", crate::prompts::persona_block(&self.persona));
            clone.predict(&sys, &format_question_with_options(&parsed_draft.question, &parsed_draft.options)).await.ok()
        } else { None };
        let comp_model = self.config.companion_model.clone();
        let final_reply = if let Some(pred) = &clone_prediction {
            self.transcript.extend_assistant_output(out_items1.clone(), "companion", &comp_model)?;
            close_other_function_calls(&out_items1, &call_id1, "deferred while refining clarifying question", &mut self.transcript)?;
            self.transcript.push(ResponseItem::function_call_output(&call_id1, format!("{CLONE_TOOL_PREFIX}{even_idx}]: {pred}")))?;
            self.transcript.sync_meter(&mut self.meter);
            self.ask_call_index += 1;
            let odd_idx = self.ask_call_index;
            let input2 = self.build_input_window(instructions, budget);
            let pre_raw_est2 = self.sent_window_raw_tokens(&input2);
            let refined = match self.llm.respond(
                ResponseRequest::new(&self.config.companion_model, &input2).with_instructions(instructions).with_tools(tools, ToolChoice::Auto).with_session_id(sid),
            ).await {
                Ok(r2) => {
                    self.meter.record_api_usage(pre_raw_est2, r2.input_tokens);
                    self.meter.add_cost(r2.cost_usd);
                    self.meter.add_cached_tokens(r2.cached_tokens);
                    let eff2 = r2.effective_model(&comp_model);
                    let (_, calls2) = normalize_tool_calls(&r2);
                    let r2_truncated = r2.incomplete_reason.is_some()
                        && (calls2.is_empty() || calls2.iter().any(|(_, _, a)| a.contains("\"_truncated_invalid_json\"")));
                    if !r2_truncated && let Some((cid2, args2, out2)) = decode_ask_response(&r2) {
                        self.transcript.extend_assistant_output(out2.clone(), "companion", &eff2)?;
                        close_other_function_calls(&out2, &cid2, "only one ask_question may be active at a time", &mut self.transcript)?;
                        self.transcript.sync_meter(&mut self.meter);
                        self.pending_call_id = Some(cid2);
                        args2
                    } else {
                        let fid = format!("ask_{odd_idx}");
                        self.transcript.extend_assistant_output(vec![ResponseItem::function_call(&fid, "ask_question", serde_json::to_string(&parsed_draft).unwrap_or_default())], "companion", &comp_model)?;
                        self.transcript.sync_meter(&mut self.meter);
                        self.pending_call_id = Some(fid);
                        parsed_draft
                    }
                }
                Err(_) => {
                    let fid = format!("ask_{odd_idx}");
                    self.transcript.extend_assistant_output(vec![ResponseItem::function_call(&fid, "ask_question", serde_json::to_string(&parsed_draft).unwrap_or_default())], "companion", &comp_model)?;
                    self.transcript.sync_meter(&mut self.meter);
                    self.pending_call_id = Some(fid);
                    parsed_draft
                }
            };
            self.ask_call_index += 1;
            refined
        } else {
            self.transcript.extend_assistant_output(out_items1.clone(), "companion", &comp_model)?;
            close_other_function_calls(&out_items1, &call_id1, "only one ask_question may be active at a time", &mut self.transcript)?;
            self.transcript.sync_meter(&mut self.meter);
            self.pending_call_id = Some(call_id1);
            self.ask_call_index += 2;
            parsed_draft
        };
        Ok(ClarifyingQuestion { question: final_reply.question, options: final_reply.options, multi_select: final_reply.multi_select, note_prompt: final_reply.note_prompt, clone_prediction })
    }

    pub async fn draft_next_question(&mut self) -> Result<ClarifyingQuestion> {
        validate_model_id(&self.config.companion_model)?;
        let sid = self.session_id();
        let ws_dir = self.config.workspace_dir.clone();
        let (instructions, mut tools, _drv) = self.prepare_runtime(&ws_dir).await;
        tools.retain(|t| matches!(t.name.as_str(), "ask_question" | "ask_project_fact" | "manage_extension" | "schedule"));
        if !self.ask_call_index.is_multiple_of(2) { self.ask_call_index += 1; }
        let even_idx = self.ask_call_index;
        let max_rounds = effective_step_limit(self.config.max_specifier_turns);
        let (mut breaker, mut parse_errs) = (RejectedCallBreaker::default(), 0usize);
        for round in 0..max_rounds {
            let input = self.build_input_window(&instructions, self.context_limit);
            let pre_raw_est = self.sent_window_raw_tokens(&input);
            let resp = self.llm.respond(ResponseRequest::new(&self.config.companion_model, &input).with_instructions(&instructions).with_tools(&tools, ToolChoice::Auto).with_session_id(&sid)).await?;
            self.meter.record_api_usage(pre_raw_est, resp.input_tokens);
            self.meter.add_cost(resp.cost_usd);
            self.meter.add_cached_tokens(resp.cached_tokens);
            let eff = resp.effective_model(&self.config.companion_model);
            let (norm_items, calls) = normalize_tool_calls(&resp);
            let truncated_calls = resp.incomplete_reason.is_some()
                && (calls.is_empty() || calls.iter().any(|(_, _, a)| a.contains("\"_truncated_invalid_json\"")));
            if truncated_calls {
                parse_errs += 1;
                if parse_errs > 5 {
                    return Err(anyhow!("Companion exceeded truncated/empty response retry limit in draft_next_question"));
                }
                self.transcript.sync_meter(&mut self.meter);
                self.transcript.push_runtime_notice(EnvelopeEvent::RuntimeNotice, "Previous response was truncated mid-output; keep reasoning concise and call `ask_question` now.", Some(self.meter.format()))?;
                continue;
            }
            let (side_calls, other_calls): (Vec<_>, Vec<_>) = calls.iter().cloned()
                .partition(|(_, n, _)| matches!(n.as_str(), "ask_project_fact" | "manage_extension" | "schedule"));
            if !side_calls.is_empty() && round + 1 < max_rounds {
                parse_errs = 0;
                let out_items: Vec<ResponseItem> = norm_items.into_iter().filter(|it| matches!(it, ResponseItem::Reasoning { .. } | ResponseItem::FunctionCall { .. })).collect();
                self.transcript.extend_assistant_output(out_items, "companion", &eff)?;
                self.transcript.sync_meter(&mut self.meter);
                let mut pending_redirect = None;
                for (i, (cid, name, raw_args)) in side_calls.iter().enumerate() {
                    let gctx = self.build_guard_ctx();
                    let (ok, out) = if is_schedule_tool(name) {
                        match parse_object_args(raw_args) {
                            Ok(v) => {
                                let gv = guard_schedule(GuardAgent::Companion, self.llm.as_ref(), &v);
                                if gv.passed { (true, self.sched.handle_tool_call(raw_args)) } else { (false, gv.feedback) }
                            }
                            Err(e) => (false, record_stage1_block(self.llm.as_ref(), GuardAgent::Companion, name, "invalid_json", format!("Blocked [invalid_json]: {e}"), "").feedback),
                        }
                    } else if name == "manage_extension" {
                        self.run_manage_extension(&gctx, raw_args, raw_args).await
                    } else {
                        self.run_ask_project_fact(&gctx, raw_args).await
                    };
                    self.transcript.sync_meter(&mut self.meter);
                    self.transcript.push_tagged_tool_output(cid, &out, Some(&self.meter))?;
                    if ok {
                        breaker.record_progress();
                    } else if let Some(msg) = breaker.track_rejection(name, raw_args, &mut pending_redirect) {
                        close_skipped_calls(&side_calls[(i + 1)..], &msg, &mut self.transcript)?;
                        close_skipped_calls(&other_calls, &msg, &mut self.transcript)?;
                        return Err(anyhow!("Companion {msg}"));
                    }
                }
                close_skipped_calls(&other_calls, "deferred while resolving side lookup; re-issue `ask_question` after reading results", &mut self.transcript)?;
                flush_breaker_redirect(pending_redirect, &mut self.transcript, &mut self.meter)?;
                continue;
            }
            if let Some((qcid, parsed_draft, out_items1)) = decode_ask_response(&resp) {
                parse_errs = 0;
                let raw_q = calls.iter().find(|(id, n, _)| id == &qcid && n == "ask_question").map(|(_, _, a)| a.as_str()).unwrap_or("{}");
                let gctx = self.build_guard_ctx();
                let (passed, feedback) = self.check_ask_question(&gctx, raw_q).await;
                if !passed {
                    self.transcript.extend_assistant_output(out_items1.clone(), "companion", &eff)?;
                    self.transcript.sync_meter(&mut self.meter);
                    self.transcript.push_tagged_tool_output(&qcid, &feedback, Some(&self.meter))?;
                    close_other_function_calls(&out_items1, &qcid, "ask_question was blocked by guard", &mut self.transcript)?;
                    let mut pending_redirect = None;
                    if let Some(msg) = breaker.track_rejection("ask_question", raw_q, &mut pending_redirect) {
                        return Err(anyhow!("Companion {msg}"));
                    }
                    flush_breaker_redirect(pending_redirect, &mut self.transcript, &mut self.meter)?;
                    if round + 1 >= max_rounds {
                        return Err(anyhow!("Companion `ask_question` was blocked by guard on final round: {feedback}"));
                    }
                    continue;
                }
                breaker.record_progress();
                return self.complete_ask_question_two_beat(qcid, parsed_draft, out_items1, even_idx, &instructions, &tools, self.context_limit, &sid).await;
            }
            parse_errs += 1;
            if parse_errs > 5 {
                return Err(anyhow!("Companion did not emit an `ask_question` tool call after {parse_errs} empty/invalid rounds"));
            }
            if round + 1 < max_rounds {
                self.transcript.sync_meter(&mut self.meter);
                self.transcript.push_runtime_notice(EnvelopeEvent::RuntimeNotice, "Call `ask_question` with a concrete question, options, note_prompt, and reason.", Some(self.meter.format()))?;
            }
        }
        Err(anyhow!("Companion did not emit an `ask_question` tool call within {max_rounds} rounds"))
    }

    pub fn build_input_window(&self, instructions: &str, budget: usize) -> Vec<ResponseItem> {
        let items = compact_companion_items(self.history(), budget.saturating_sub(instructions.len().div_ceil(4) + 16));
        project_pending_questions_for_wire(items)
    }

    pub async fn ingest_user_answer(
        &mut self, question: &ClarifyingQuestion, answer: &UserAnswer, rag: Option<(&mut RagStore, &dyn Embedder)>,
        jsonl_path: Option<&Path>, project: &str, chat_id: &str,
    ) -> Result<TurnSummary> {
        let (response, thinking) = (answer.formatted_response(), answer.thinking_text(""));
        self.turns_summarized += 1;
        let note_part = answer.note.as_ref().map(|n| format!("\nUser reasoning: {n}")).unwrap_or_default();
        self.human_turns.push(format!("Q: {}\nUser answer: {response}{note_part}", question.question));
        system_log::emit(self.config.project_id.as_deref(), self.config.conversation_id.as_deref(), SystemEventKind::UserMessage {
            channel: "ask_question_answer".into(), chars: response.len() + thinking.len(), attachments: 0,
        });
        let think_part = answer.note.as_ref().map(|n| format!("\n[User Reasoning (<think>)]: {n}")).unwrap_or_default();
        let user_turn_msg = format!("{USER_ANSWER_PREFIX}{response}{think_part}");
        let ans_now = now_unix_ms();
        if let Some(call_id) = self.pending_call_id.take() {
            let has_output = self.transcript.items.iter().any(|it| matches!(it, ResponseItem::FunctionCallOutput { call_id: c, .. } if c == &call_id));
            let trailing_tool_turn = self.transcript.items.iter().rev()
                .take_while(|it| matches!(it, ResponseItem::FunctionCall { .. } | ResponseItem::FunctionCallOutput { .. }))
                .any(|it| matches!(it, ResponseItem::FunctionCall { call_id: c, .. } if c == &call_id));
            if !has_output && trailing_tool_turn {
                let env_str = render_envelope(Entity::User, EnvelopeEvent::UserAnswer, self.transcript.reply_channel(), &user_turn_msg, &EnvelopeMeta::default(), ans_now, ans_now);
                self.transcript.push_with_meta(ResponseItem::function_call_output(call_id, env_str), Some(ItemMeta::message(Entity::User.meta_key(), ans_now, ans_now)))?;
            } else {
                self.transcript.push_envelope(Entity::User, EnvelopeEvent::UserAnswer, &format!("{USER_ANSWER_PREFIX}[On \"{}\"]: {response}{think_part}", question.question), EnvelopeMeta::default(), ans_now)?;
            }
        } else {
            self.transcript.push_envelope(Entity::User, EnvelopeEvent::UserAnswer, &user_turn_msg, EnvelopeMeta::default(), ans_now)?;
        }

        let mut media_paths = Vec::new();
        for entry in fs::read_dir(self.config.conversation_dir.join("attachments")).into_iter().flatten().flatten() {
            let p = entry.path();
            if self.ingested_attachments.insert(p.clone()) && let Some(stored) = ingest_image_ref(&UserSettings::data_dir(), &p.to_string_lossy()) {
                media_paths.push(stored);
            }
        }
        if let Some(path) = jsonl_path {
            record_qa_turn_with_media(rag, path, project, chat_id, &question.question, &question.options, &response, thinking, &media_paths)?;
        } else if let Some((store, emb)) = rag {
            let b64s: Vec<String> = media_paths.iter().filter_map(|m| resolve_media_to_base64(&UserSettings::data_dir(), m)).collect();
            store.add_message_multimodal(emb, project, chat_id, &question.question, &response, thinking, "companion_qa", &media_paths, &b64s)?;
        }
        Ok(TurnSummary { turn_no: self.turns_summarized, question: question.question.clone(), response, note: answer.note.clone(), media_paths })
    }
}

fn build_companion_sys(config: &MochiConfig, persona: &str, headless: bool, full_log: Option<&str>) -> String {
    companion_system_prompt(
        persona, &config.workspace_dir.display().to_string(), &config.conv_scratchpad_dir().display().to_string(),
        &config.project_scratchpad_dir().display().to_string(), &config.conv_assets_dir().display().to_string(),
        &config.extensions_dir().display().to_string(), &config.ephemeral_extensions_dir().display().to_string(),
        config.web_research_enabled, headless, full_log,
    )
}

pub fn parse_clarifying_question(raw_args: &str, clone_prediction: Option<String>) -> Option<ClarifyingQuestion> {
    let args = serde_json::from_value::<AskQuestionArgs>(extract_json_value(raw_args).ok()?).ok()?;
    (!args.question.trim().is_empty()).then_some(ClarifyingQuestion {
        question: args.question, options: args.options, multi_select: args.multi_select, note_prompt: args.note_prompt, clone_prediction,
    })
}

fn parse_ask_args(args_str: &str) -> AskQuestionArgs {
    extract_json_value(args_str).ok().and_then(|v| serde_json::from_value(v).ok()).unwrap_or_else(|| AskQuestionArgs {
        question: args_str.trim().to_string(), options: Vec::new(), multi_select: false, note_prompt: default_note_prompt(),
    })
}

fn decode_ask_response(resp: &ModelResponse) -> Option<(String, AskQuestionArgs, Vec<ResponseItem>)> {
    let (norm_items, calls) = normalize_tool_calls(resp);
    let (cid, _, args_str) = calls.into_iter().find(|(_, n, _)| n == "ask_question")?;
    let preserved = norm_items.into_iter().filter(|it| matches!(it, ResponseItem::Reasoning { .. } | ResponseItem::FunctionCall { .. })).collect();
    Some((cid, parse_ask_args(&args_str), preserved))
}

pub const MAX_HISTORY_RECORDS: usize = 500;

pub fn load_history_records(path: &Path) -> Vec<TranscriptRecord> {
    use std::io::{BufRead, BufReader, Read};
    let Ok(file) = fs::File::open(path) else { return Vec::new(); };
    let mut reader = BufReader::new(file);
    let mut ring = std::collections::VecDeque::with_capacity(MAX_HISTORY_RECORDS + 1);
    let mut buf = Vec::with_capacity(4096);
    loop {
        buf.clear();
        let Ok(n) = (&mut reader).take(256 * 1024).read_until(b'\n', &mut buf) else { break; };
        if n == 0 { break; }
        let hit_cap = n == 256 * 1024 && !buf.ends_with(b"\n");
        if hit_cap {
            let mut discard = Vec::new();
            let _ = reader.read_until(b'\n', &mut discard);
            continue;
        }
        if let Ok(line) = std::str::from_utf8(&buf)
            && let Ok(rec) = serde_json::from_str::<TranscriptRecord>(line.trim())
        {
            if ring.len() >= MAX_HISTORY_RECORDS { ring.pop_front(); }
            ring.push_back(rec);
        }
    }
    ring.into_iter().collect()
}

pub fn compact_companion_items(history: &[ResponseItem], budget: usize) -> Vec<ResponseItem> {
    let total_tokens = |xs: &[ResponseItem]| -> usize { xs.iter().map(ResponseItem::estimated_tokens).sum() };
    if total_tokens(history) <= budget { return history.to_vec(); }
    let clone_ids: HashSet<&str> = history.iter().filter_map(|it| match it {
        ResponseItem::FunctionCallOutput { call_id, output } if output.starts_with(CLONE_TOOL_PREFIX) => Some(call_id.as_str()),
        _ => None,
    }).collect();
    let stripped: Vec<ResponseItem> = history.iter().enumerate().filter(|(i, it)| !match it {
        ResponseItem::FunctionCall { call_id, .. } | ResponseItem::FunctionCallOutput { call_id, .. } => clone_ids.contains(call_id.as_str()),
        ResponseItem::Reasoning { .. } => matches!(history.get(i + 1), Some(ResponseItem::FunctionCall { call_id, .. }) if clone_ids.contains(call_id.as_str())),
        _ => false,
    }).map(|(_, it)| it.clone()).collect();
    let mut slice: &[ResponseItem] = &stripped;
    while total_tokens(slice) > budget {
        let answered_ids: HashSet<&str> = slice.iter().filter_map(|it| match it {
            ResponseItem::FunctionCallOutput { call_id, output } if is_user_answer_text(output) || output == PENDING_WIRE_NOTE => Some(call_id.as_str()),
            _ => None,
        }).collect();
        let qa_starts: Vec<usize> = slice.iter().enumerate().filter_map(|(idx, it)| {
            matches!(it, ResponseItem::FunctionCall { call_id, name, .. } if name == "ask_question" && answered_ids.contains(call_id.as_str())).then_some(idx)
        }).collect();
        if qa_starts.len() >= 2 { slice = &slice[qa_starts[qa_starts.len() - qa_starts.len() / 2]..]; continue; }
        let msg_starts: Vec<usize> = slice.iter().enumerate().filter_map(|(idx, it)| matches!(it, ResponseItem::Message { role: MessageRole::User, .. }).then_some(idx)).collect();
        if msg_starts.len() >= 2 { slice = &slice[msg_starts[msg_starts.len() - msg_starts.len() / 2]..]; continue; }
        break;
    }
    let start = slice.iter().position(|it| !it.is_function_call_output()).unwrap_or(slice.len());
    slice[start..].to_vec()
}

fn project_pending_questions_for_wire(items: Vec<ResponseItem>) -> Vec<ResponseItem> {
    let answered: HashSet<String> = items.iter().filter_map(|it| match it {
        ResponseItem::FunctionCallOutput { call_id, .. } => Some(call_id.clone()),
        _ => None,
    }).collect();
    let len = items.len();
    let mut out = Vec::with_capacity(len + 1);
    for (i, item) in items.into_iter().enumerate() {
        let cid = match &item {
            ResponseItem::FunctionCall { call_id, name, .. } if name == "ask_question" && !answered.contains(call_id) && i + 1 < len => Some(call_id.clone()),
            _ => None,
        };
        out.push(item);
        if let Some(id) = cid { out.push(ResponseItem::function_call_output(id, PENDING_WIRE_NOTE)); }
    }
    out
}
