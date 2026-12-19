use crate::{
    agent_runtime::RejectedCallBreaker,
    config::MochiConfig,
    envelope::{Entity, EnvelopeEvent, EnvelopeMeta, ReplyChannel, render_envelope},
    exa::ALL_SEARCH_CATEGORIES,
    freehand::normalize_tool_calls,
    llm::{LlmClient, ResponseItem, ResponseRequest, ToolChoice, now_unix_ms},
    openai_types::ToolDefinition,
    prompts::{envelope_protocol_rule, extract_json_value, peers_legend, reactive_tool_execution_rule, ste100_style_rule},
    protocol::{
        DelegationPacket, FOLLOWUP_REQUIRED_KEYS, FollowUpPacket, delegation_lookup_schema_for,
        followup_schema_properties, is_placeholder_sentinel, is_schema_echo,
    },
    system_log::{self, SystemEventKind},
    tinyfish::TinyFetchFormat,
    tool_guard::{
        GuardAgent, GuardContext, guard_web_fetch, guard_web_research_kill,
        guard_web_research_send, guard_web_research_spawn, guard_web_search, record_stage1_block,
    },
    web_fetch::{FetchOptions, WebFetcher},
    web_search::{RustXngClient, SearchOptions},
};
use anyhow::{Result, anyhow};
use futures::future::join_all;
use serde_json::{Value, json};
use std::{
    collections::{HashMap, VecDeque},
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    sync::{Arc, atomic::{AtomicBool, AtomicUsize, Ordering}},
    time::Instant,
};
use tokio::{sync::{Mutex, Semaphore, mpsc}, task::JoinHandle};

const MAX_CONCURRENT_WORKERS: usize = 6;
const MAX_THREADS_IN_RAM: usize = 16;

pub fn is_web_research_tool(name: &str) -> bool { matches!(name, "web_research_spawn" | "web_research_send" | "web_research_kill") }
pub async fn sleep_until_next_result(mgr: &mut WebResearchManager) -> Option<ResearchNotification> {
    if mgr.active_count() == 0 { mgr.drain_completed().into_iter().next() } else { mgr.wait_for_next().await }
}

#[derive(Clone)]
pub struct WebToolkit { pub search: Arc<RustXngClient>, pub fetch: Arc<WebFetcher> }
impl WebToolkit {
    pub fn new(data_dir: PathBuf, port: u16, external_url: Option<String>) -> Self {
        Self { search: Arc::new(RustXngClient::new(data_dir, port, external_url)), fetch: Arc::new(WebFetcher::default()) }
    }
}

#[derive(Debug, Clone)]
pub struct ResearchNotification { pub research_id: String, pub ok: bool, pub report: String }
#[derive(Default)]
struct WorkerGuardState { prohibitions: Vec<String>, queries_run: Vec<String>, urls_fetched: Vec<String> }
struct WorkerSlot { handle: Option<JoinHandle<()>>, history: Arc<Mutex<Vec<ResponseItem>>>, guard_state: Arc<Mutex<WorkerGuardState>>, running: Arc<AtomicBool>, plan_norm: String }

fn merge_prohibitions(dst: &mut Vec<String>, src: &[String]) {
    for p in src {
        let t = p.trim();
        if !t.is_empty()
            && !is_placeholder_sentinel(t)
            && !dst.iter().any(|x| x.eq_ignore_ascii_case(t))
        {
            dst.push(t.to_string());
        }
    }
}

pub struct WebResearchManager {
    config: MochiConfig, llm: Arc<dyn LlmClient>, model: String, toolkit: WebToolkit, spill_dir: Option<PathBuf>,
    session_prefix: String, max_steps: usize, prohibitions: Vec<String>, sem: Arc<Semaphore>, next_id: AtomicUsize,
    slots: HashMap<String, WorkerSlot>, lru_order: VecDeque<String>,
    tx: mpsc::UnboundedSender<ResearchNotification>, rx: mpsc::UnboundedReceiver<ResearchNotification>,
}

impl WebResearchManager {
    pub fn new(llm: Arc<dyn LlmClient>, model: String, toolkit: WebToolkit, spill_dir: Option<PathBuf>) -> Self {
        let (tx, rx) = mpsc::unbounded_channel();
        Self {
            config: MochiConfig::for_workspace("."), llm, model, toolkit, spill_dir,
            session_prefix: "mochi:global:default:web_research:worker".into(), max_steps: 0,
            prohibitions: Vec::new(),
            sem: Arc::new(Semaphore::new(MAX_CONCURRENT_WORKERS)), next_id: AtomicUsize::new(1),
            slots: HashMap::new(), lru_order: VecDeque::new(), tx, rx,
        }
    }
    pub fn with_config(mut self, config: MochiConfig) -> Self { self.config = config; self }
    pub fn with_session_prefix(mut self, prefix: impl Into<String>) -> Self { self.session_prefix = prefix.into(); self }
    pub fn with_max_steps(mut self, max_steps: usize) -> Self { self.max_steps = max_steps; self }
    pub fn with_prohibitions(mut self, prohibitions: Vec<String>) -> Self { self.set_prohibitions(prohibitions); self }
    pub fn set_prohibitions(&mut self, prohibitions: Vec<String>) {
        self.prohibitions.clear();
        merge_prohibitions(&mut self.prohibitions, &prohibitions);
    }
    pub fn active_count(&self) -> usize { self.slots.values().filter(|s| s.running.load(Ordering::Relaxed)).count() }
    pub fn has_slot(&self, research_id: &str) -> bool { self.slots.contains_key(research_id) }

    fn normalize_objective(objective: &str) -> String {
        objective.split_whitespace().collect::<Vec<_>>().join(" ").to_ascii_lowercase()
    }

    pub fn check_duplicate_objective(&self, objective: &str) -> Option<String> {
        let plan_norm = Self::normalize_objective(objective);
        if plan_norm.is_empty() { return None; }
        let (id, slot) = self.slots.iter().find(|(_, s)| s.plan_norm == plan_norm)?;
        if slot.running.load(Ordering::Relaxed) {
            Some(format!("duplicate: research '{id}' is already running for this objective; end your turn with NO tool calls to sleep until its report arrives"))
        } else {
            Some(format!("duplicate: research '{id}' already completed for this objective; reuse its delivered report or call `web_research_send` with a new FollowUpPacket"))
        }
    }

    pub fn check_send_target(&self, research_id: &str) -> Result<()> {
        let slot = self.slots.get(research_id).ok_or_else(|| anyhow!("unknown research_id '{research_id}'"))?;
        if slot.running.load(Ordering::Relaxed) {
            return Err(anyhow!("research '{research_id}' is still running; end your turn with NO tool calls to sleep until its report arrives (never poll), or call `web_research_kill` to stop it"));
        }
        Ok(())
    }

    fn build_worker_ctx(&self, rid: String, history: Arc<Mutex<Vec<ResponseItem>>>, guard_state: Arc<Mutex<WorkerGuardState>>, running: Arc<AtomicBool>) -> WorkerCtx {
        WorkerCtx {
            config: self.config.clone(), session_id: format!("{}-{rid}", self.session_prefix), rid,
            llm: Arc::clone(&self.llm), model: self.model.clone(), tk: self.toolkit.clone(), max_steps: self.max_steps,
            sem: Arc::clone(&self.sem), history, guard_state, running, tx: self.tx.clone(), spill_dir: self.spill_dir.clone(),
        }
    }

    pub fn spawn_packet(&mut self, pkt: &DelegationPacket, caller: Entity) -> Result<String> {
        let mut merged_pkt = pkt.clone();
        merge_prohibitions(&mut merged_pkt.boundaries.prohibitions, &self.prohibitions);
        let toml_text = merged_pkt.to_toml_string()?;
        if let Some(dup_msg) = self.check_duplicate_objective(&merged_pkt.mission.objective) { return Err(anyhow!("{dup_msg}")); }
        let plan_norm = Self::normalize_objective(&merged_pkt.mission.objective);
        let id = format!("wr-{}", self.next_id.fetch_add(1, Ordering::Relaxed));
        let now = now_unix_ms();
        let env = render_envelope(
            caller, EnvelopeEvent::Delegation, ReplyChannel::ReportToSender { recipient: Entity::WebResearchAgent },
            &toml_text, &EnvelopeMeta::default(), now, now,
        );
        let history = Arc::new(Mutex::new(vec![ResponseItem::user(env)]));
        let guard_state = Arc::new(Mutex::new(WorkerGuardState { prohibitions: merged_pkt.boundaries.prohibitions, ..Default::default() }));
        let running = Arc::new(AtomicBool::new(true));
        let ctx = self.build_worker_ctx(id.clone(), Arc::clone(&history), Arc::clone(&guard_state), Arc::clone(&running));
        let handle = tokio::spawn(async move { run_worker_task(ctx).await });
        self.slots.insert(id.clone(), WorkerSlot { handle: Some(handle), history, guard_state, running, plan_norm });
        self.touch_lru(&id);
        Ok(id)
    }

    pub fn send_packet(&mut self, research_id: &str, pkt: &FollowUpPacket, caller: Entity) -> Result<String> {
        self.send_packet_with_extra_prohibitions(research_id, pkt, caller, &[])
    }

    fn send_packet_with_extra_prohibitions(&mut self, research_id: &str, pkt: &FollowUpPacket, caller: Entity, extra_prohibs: &[String]) -> Result<String> {
        self.check_send_target(research_id)?;
        let delta_toml = pkt.to_toml_string()?;
        let (history, guard_state, running) = {
            let slot = self.slots.get(research_id).ok_or_else(|| anyhow!("unknown research_id '{research_id}'"))?;
            (Arc::clone(&slot.history), Arc::clone(&slot.guard_state), Arc::clone(&slot.running))
        };
        let mut merged_extra = self.prohibitions.clone();
        merge_prohibitions(&mut merged_extra, extra_prohibs);
        let ctx = self.build_worker_ctx(research_id.to_string(), history, guard_state, running);
        ctx.running.store(true, Ordering::Relaxed);
        let handle = tokio::spawn(async move {
            if !merged_extra.is_empty() {
                let mut gs = ctx.guard_state.lock().await;
                merge_prohibitions(&mut gs.prohibitions, &merged_extra);
            }
            let now = now_unix_ms();
            let env = render_envelope(
                caller, EnvelopeEvent::FollowUpDelta, ReplyChannel::ReportToSender { recipient: Entity::WebResearchAgent },
                &delta_toml, &EnvelopeMeta::default(), now, now,
            );
            ctx.history.lock().await.push(ResponseItem::user(env));
            run_worker_task(ctx).await;
        });
        if let Some(slot) = self.slots.get_mut(research_id) { slot.handle = Some(handle); }
        self.touch_lru(research_id);
        Ok(format!("ok ({research_id})"))
    }

    pub fn kill(&mut self, research_id: &str) -> String {
        if let Some(mut slot) = self.slots.remove(research_id) {
            if let Some(h) = slot.handle.take() { h.abort(); }
            slot.running.store(false, Ordering::Relaxed);
            self.lru_order.retain(|x| x != research_id);
            format!("ok (killed {research_id})")
        } else {
            format!("not found: {research_id}")
        }
    }

    pub fn drain_completed(&mut self) -> Vec<ResearchNotification> {
        let mut out = Vec::new();
        while let Ok(n) = self.rx.try_recv() { out.push(n); }
        self.evict_old_completed();
        out
    }

    pub async fn wait_for_next(&mut self) -> Option<ResearchNotification> {
        if let Ok(n) = self.rx.try_recv() { self.evict_old_completed(); return Some(n); }
        if self.active_count() == 0 { return None; }
        let n = self.rx.recv().await;
        self.evict_old_completed();
        n
    }

    pub fn kill_all(&mut self) {
        for (_, mut slot) in self.slots.drain() { if let Some(h) = slot.handle.take() { h.abort(); } }
        self.lru_order.clear();
    }

    fn touch_lru(&mut self, id: &str) {
        self.lru_order.retain(|x| x != id);
        self.lru_order.push_back(id.to_string());
        self.evict_old_completed();
    }

    fn evict_old_completed(&mut self) {
        while self.slots.len() > MAX_THREADS_IN_RAM {
            let Some(pos) = self.lru_order.iter().position(|id| self.slots.get(id).is_some_and(|s| !s.running.load(Ordering::Relaxed))) else { break };
            if let Some(id) = self.lru_order.remove(pos) { self.slots.remove(&id); }
        }
    }
}

impl Drop for WebResearchManager { fn drop(&mut self) { self.kill_all(); } }

struct WorkerCtx {
    config: MochiConfig, rid: String, session_id: String, llm: Arc<dyn LlmClient>, model: String, tk: WebToolkit,
    max_steps: usize, sem: Arc<Semaphore>, history: Arc<Mutex<Vec<ResponseItem>>>, guard_state: Arc<Mutex<WorkerGuardState>>,
    running: Arc<AtomicBool>, tx: mpsc::UnboundedSender<ResearchNotification>, spill_dir: Option<PathBuf>,
}

struct WorkerPanicGuard { rid: String, running: Arc<AtomicBool>, tx: mpsc::UnboundedSender<ResearchNotification>, delivered: bool }
impl Drop for WorkerPanicGuard {
    fn drop(&mut self) {
        self.running.store(false, Ordering::Relaxed);
        if !self.delivered {
            let _ = self.tx.send(ResearchNotification { research_id: self.rid.clone(), ok: false, report: "Research worker terminated unexpectedly.".into() });
        }
    }
}

async fn run_worker_task(ctx: WorkerCtx) {
    let mut guard = WorkerPanicGuard { rid: ctx.rid.clone(), running: Arc::clone(&ctx.running), tx: ctx.tx.clone(), delivered: false };
    let Ok(_permit) = Arc::clone(&ctx.sem).acquire_owned().await else { return };
    let res = execute_worker_loop(&ctx).await;
    if let Some(dir) = &ctx.spill_dir { let _ = spill_history_to_disk(dir, &ctx.rid, &ctx.history.lock().await); }
    ctx.running.store(false, Ordering::Relaxed);
    let notif = match res {
        Ok(report) => ResearchNotification { research_id: ctx.rid, ok: true, report },
        Err(e) => ResearchNotification { research_id: ctx.rid, ok: false, report: format!("Research error: {e}") },
    };
    let _ = ctx.tx.send(notif);
    guard.delivered = true;
}

async fn execute_worker_loop(ctx: &WorkerCtx) -> Result<String> {
    let tools = worker_web_tools();
    let instructions = format!(
        "You are Mochi's WebResearchAgent (public-web extraction worker). You have ONLY public `web_search` and `web_fetch` (zero local file access). Follow the TOML DelegationPacket strictly, obey every rule in `boundaries.prohibitions`, dig past marketing copy to primary sources/issues/benchmarks, and deliver a complete cited report matching `acceptance.expected_output` (caller cannot see your search history). Keep queries and fetches token-efficient.\n{}\n{}\n{}\n{}",
        peers_legend(Entity::WebResearchAgent),
        envelope_protocol_rule(ReplyChannel::ReportToSender { recipient: Entity::WebResearchAgent }),
        reactive_tool_execution_rule(false, false), ste100_style_rule(80, None),
    );
    let step_limit = crate::config::effective_step_limit(ctx.max_steps);
    let mut breaker = RejectedCallBreaker::default();
    let mut parse_errs = 0usize;
    let push_notice = |hist: &mut Vec<ResponseItem>, msg: &str| {
        let now = now_unix_ms();
        hist.push(ResponseItem::user(render_envelope(
            Entity::MochiRuntime, EnvelopeEvent::RuntimeNotice,
            ReplyChannel::ReportToSender { recipient: Entity::WebResearchAgent },
            msg, &EnvelopeMeta::default(), now, now,
        )));
    };
    for _ in 0..step_limit {
        let snap = ctx.history.lock().await.clone();
        let resp = ctx.llm.respond(ResponseRequest::new(&ctx.model, &snap).with_instructions(&instructions).with_tools(&tools, ToolChoice::Auto).with_session_id(&ctx.session_id)).await?;
        let (out_items, calls) = normalize_tool_calls(&resp);
        let truncated_calls = resp.incomplete_reason.is_some()
            && (calls.is_empty() || calls.iter().any(|(_, _, a)| a.contains("\"_truncated_invalid_json\"")));
        if truncated_calls {
            parse_errs += 1;
            if parse_errs > 5 {
                return Err(anyhow!("WebResearchAgent exceeded truncated/empty response retry limit"));
            }
            let mut h = ctx.history.lock().await;
            push_notice(
                &mut h,
                "Previous response was truncated mid-output; keep reasoning concise and emit valid `web_search`/`web_fetch` calls or deliver your concise cited report.",
            );
            continue;
        }
        ctx.history.lock().await.extend(out_items);
        if calls.is_empty() {
            let txt = resp.output_text().trim().to_string();
            if txt.is_empty() {
                parse_errs += 1;
                if parse_errs > 5 {
                    return Err(anyhow!("WebResearchAgent exceeded empty response retry limit"));
                }
                let mut h = ctx.history.lock().await;
                push_notice(
                    &mut h,
                    "Empty response received; emit `web_search`/`web_fetch` tool calls or deliver your concise cited report.",
                );
                continue;
            }
            return Ok(txt);
        }
        parse_errs = 0;
        let (prohibitions, already_q, already_u) = {
            let gs = ctx.guard_state.lock().await;
            (gs.prohibitions.clone(), gs.queries_run.clone(), gs.urls_fetched.clone())
        };
        let gctx = GuardContext { prohibitions, ..Default::default() };
        let results = join_all(calls.into_iter().map(|(cid, name, args)| {
            let (tk_c, cfg_c, llm_c, ctx_c, aq, au) = (ctx.tk.clone(), ctx.config.clone(), Arc::clone(&ctx.llm), gctx.clone(), already_q.clone(), already_u.clone());
            async move {
                let res = run_worker_tool_guarded(&cfg_c, llm_c.as_ref(), &ctx_c, &tk_c, &cid, &name, &args, &aq, &au).await;
                (cid, name, args, res)
            }
        })).await;
        let (mut h_guard, mut gs_guard, mut pending_redirect) = (ctx.history.lock().await, ctx.guard_state.lock().await, None::<String>);
        let mut abort_msg: Option<String> = None;
        for (cid, name, args, res) in results {
            if let Some(ref msg) = abort_msg {
                h_guard.push(ResponseItem::function_call_output(cid, format!("Skipped `{name}`: {msg}")));
                continue;
            }
            if let Some(q) = res.ran_query { gs_guard.queries_run.push(q); }
            gs_guard.urls_fetched.extend(res.ran_urls);
            if res.blocked {
                if let Some(msg) = breaker.track_rejection(&name, &args, &mut pending_redirect) {
                    abort_msg = Some(msg);
                }
            } else if res.ok {
                breaker.record_progress();
            }
            h_guard.push(ResponseItem::function_call_output(cid, res.output));
        }
        if let Some(msg) = abort_msg {
            return Err(anyhow!("WebResearchAgent {msg}"));
        }
        if let Some(r) = pending_redirect {
            push_notice(&mut h_guard, &r);
        }
    }
    let mut snap = ctx.history.lock().await.clone();
    let now = now_unix_ms();
    snap.push(ResponseItem::user(render_envelope(
        Entity::MochiRuntime, EnvelopeEvent::RuntimeNotice,
        ReplyChannel::ReportToSender { recipient: Entity::WebResearchAgent },
        "Step budget reached. Synthesize ONLY the verified facts and source URLs already fetched.",
        &EnvelopeMeta::default(), now, now,
    )));
    let final_resp = ctx.llm.respond(ResponseRequest::new(&ctx.model, &snap).with_instructions(&instructions).with_tools(&tools, ToolChoice::None).with_session_id(&ctx.session_id)).await?;
    Ok(final_resp.output_text().trim().to_string())
}

struct WorkerToolOutcome { output: String, ok: bool, blocked: bool, ran_query: Option<String>, ran_urls: Vec<String> }

#[allow(clippy::too_many_arguments)]
async fn run_worker_tool_guarded(
    config: &MochiConfig, llm: &dyn LlmClient, gctx: &GuardContext, tk: &WebToolkit,
    call_id: &str, name: &str, args: &str, already_q: &[String], already_u: &[String],
) -> WorkerToolOutcome {
    let Ok(v) = extract_json_value(args) else {
        return WorkerToolOutcome { output: format!("Invalid JSON args for {name}"), ok: false, blocked: true, ran_query: None, ran_urls: Vec::new() };
    };
    if !v.is_object() || v.get("_truncated_invalid_json").and_then(Value::as_bool) == Some(true) {
        return WorkerToolOutcome { output: format!("Invalid JSON args for {name}"), ok: false, blocked: true, ran_query: None, ran_urls: Vec::new() };
    }
    let t0 = Instant::now();
    match name {
        "web_search" => {
            let q = v.get("query").and_then(Value::as_str).unwrap_or("");
            let verdict = guard_web_search(config, llm, gctx, q, already_q).await;
            if !verdict.passed { return WorkerToolOutcome { output: verdict.feedback, ok: false, blocked: true, ran_query: None, ran_urls: Vec::new() }; }
            let opts = SearchOptions {
                category: v.get("category").and_then(Value::as_str),
                limit: v.get("limit").and_then(Value::as_u64).map(|n| n as usize).unwrap_or(8),
                fresh: v.get("fresh").and_then(Value::as_bool).unwrap_or(false),
                location: v.get("location").and_then(Value::as_str),
                language: v.get("language").and_then(Value::as_str),
                page: v.get("page").and_then(Value::as_u64).map(|n| n as usize),
            };
            let (ok, out) = match tk.search.search_full(q, opts).await {
                Ok(r) => (true, r.format_compact()),
                Err(e) => (false, format!("web_search error: {e}")),
            };
            emit_web_exec(config, "web_search", call_id, ok, t0.elapsed().as_millis() as u64, out.len());
            WorkerToolOutcome { output: out, ok, blocked: false, ran_query: ok.then(|| q.trim().to_string()), ran_urls: Vec::new() }
        }
        "web_fetch" => {
            let urls: Vec<String> = v.get("urls").and_then(Value::as_array)
                .map(|a| a.iter().filter_map(|u| u.as_str().map(str::to_string)).collect()).unwrap_or_default();
            let verdict = guard_web_fetch(config, llm, gctx, &urls, already_u).await;
            if !verdict.passed { return WorkerToolOutcome { output: verdict.feedback, ok: false, blocked: true, ran_query: None, ran_urls: Vec::new() }; }
            let opts = FetchOptions {
                format: TinyFetchFormat::parse(v.get("format").and_then(Value::as_str)),
                render: v.get("render").and_then(Value::as_bool).unwrap_or(false),
            };
            let mut succeeded_urls = Vec::new();
            let (ok, out) = if urls.len() > 1 {
                let results = tk.fetch.fetch_batch(&urls, opts).await;
                let parts: Vec<String> = results.into_iter().enumerate().map(|(i, r)| match r {
                    Ok(p) => { if let Some(u) = urls.get(i) { succeeded_urls.push(u.clone()); } p.format_compact() }
                    Err(e) => format!("URL[{}] ({}) error: {e}", i + 1, urls.get(i).map(String::as_str).unwrap_or("")),
                }).collect();
                (!succeeded_urls.is_empty(), parts.join("\n\n---\n\n"))
            } else {
                match tk.fetch.fetch_with_options(&urls[0], opts).await {
                    Ok(p) => { succeeded_urls.push(urls[0].clone()); (true, p.format_compact()) }
                    Err(e) => (false, format!("web_fetch error: {e}")),
                }
            };
            emit_web_exec(config, "web_fetch", call_id, ok, t0.elapsed().as_millis() as u64, out.len());
            WorkerToolOutcome { output: out, ok, blocked: false, ran_query: None, ran_urls: succeeded_urls }
        }
        other => WorkerToolOutcome { output: format!("Unknown tool '{other}'"), ok: false, blocked: true, ran_query: None, ran_urls: Vec::new() },
    }
}

fn emit_web_exec(config: &MochiConfig, tool: &str, call_id: &str, ok: bool, duration_ms: u64, out_chars: usize) {
    system_log::emit(config.project_id.as_deref(), config.conversation_id.as_deref(), SystemEventKind::ToolExec {
        agent: GuardAgent::WebResearchAgent.as_str().into(), tool: tool.into(), call_id: call_id.into(), ok, duration_ms, out_chars, withheld_budget: false,
    });
}

fn spill_history_to_disk(dir: &Path, rid: &str, items: &[ResponseItem]) -> Result<()> {
    fs::create_dir_all(dir)?;
    let mut f = OpenOptions::new().create(true).truncate(true).write(true).open(dir.join(format!("{rid}.jsonl")))?;
    for item in items { writeln!(f, "{}", serde_json::to_string(item)?)?; }
    Ok(())
}

pub fn worker_web_tools() -> Vec<ToolDefinition> {
    let mut cat_enum: Vec<Value> = ALL_SEARCH_CATEGORIES.iter().map(|c| json!(c)).collect();
    cat_enum.push(Value::Null);
    vec![
        ToolDefinition::function(
            "web_search",
            "Search the public web with optional category, location, language, pagination, and freshness.",
            json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Public search query." },
                    "category": { "type": ["string", "null"], "enum": cat_enum, "description": "Category (null if unused)." },
                    "fresh": { "type": ["boolean", "null"], "description": "Live/fresh results (null/false default)." },
                    "location": { "type": ["string", "null"], "description": "Region e.g. US, JP (null if unused)." },
                    "language": { "type": ["string", "null"], "description": "Lang e.g. en, ja (null if unused)." },
                    "page": { "type": ["integer", "null"], "minimum": 0, "maximum": 10, "description": "Page 0-10 (null = 0)." },
                    "limit": { "type": ["integer", "null"], "minimum": 1, "maximum": 10, "description": "Max 1-10 (null = 8)." }
                },
                "required": ["query", "category", "fresh", "location", "language", "page", "limit"],
                "additionalProperties": false
            }),
        ),
        ToolDefinition::function(
            "web_fetch",
            "Fetch 1..=10 primary source URLs in parallel.",
            json!({
                "type": "object",
                "properties": {
                    "urls": { "type": "array", "items": { "type": "string" }, "minItems": 1, "maxItems": 10, "description": "1..=10 source URLs." },
                    "format": { "type": ["string", "null"], "enum": ["markdown", "html", "json", null], "description": "Format (null = markdown)." },
                    "render": { "type": ["boolean", "null"], "description": "JS render (null/false default)." }
                },
                "required": ["urls", "format", "render"],
                "additionalProperties": false
            }),
        ),
    ]
}

pub struct WebResearchCallOutcome { pub dispatched: bool, pub blocked: bool, pub output: String }

pub async fn handle_web_research_call_guarded(
    agent: GuardAgent, config: &MochiConfig, llm: &dyn LlmClient, gctx: &GuardContext,
    mgr: &mut WebResearchManager, name: &str, args: &str,
) -> Option<WebResearchCallOutcome> {
    if !is_web_research_tool(name) { return None; }
    let Ok(v) = extract_json_value(args) else {
        return Some(WebResearchCallOutcome { dispatched: false, blocked: true, output: format!("Invalid JSON args for {name}") });
    };
    if !v.is_object() || v.get("_truncated_invalid_json").and_then(Value::as_bool) == Some(true) {
        return Some(WebResearchCallOutcome { dispatched: false, blocked: true, output: format!("Invalid JSON args for {name}") });
    }
    let caller = agent.entity();
    Some(match name {
        "web_research_spawn" => {
            let include_prohibs = agent == GuardAgent::Companion;
            if let Some(obj) = v.get("objective").and_then(Value::as_str)
                && !is_placeholder_sentinel(obj) && !is_schema_echo(obj)
                && let Some(dup) = mgr.check_duplicate_objective(obj)
            {
                return Some(WebResearchCallOutcome { dispatched: false, blocked: true, output: record_stage1_block(llm, agent, "web_research_spawn", "duplicate_objective", format!("Blocked [duplicate_objective]: {dup}"), obj).feedback });
            }
            let verdict = guard_web_research_spawn(agent, config, llm, gctx, &v).await;
            if !verdict.passed { return Some(WebResearchCallOutcome { dispatched: false, blocked: true, output: verdict.feedback }); }
            let Ok(mut pkt) = DelegationPacket::parse_and_validate_stage1_lookup(&v, include_prohibs) else {
                return Some(WebResearchCallOutcome { dispatched: false, blocked: true, output: "Invalid web_research_spawn packet".into() });
            };
            // Deterministically inherit active task prohibitions so downstream workers never need to copy-paste them.
            merge_prohibitions(&mut pkt.boundaries.prohibitions, &gctx.active_prohibitions());
            match mgr.spawn_packet(&pkt, caller) {
                Ok(id) => WebResearchCallOutcome { dispatched: true, blocked: false, output: format!("ok ({id})") },
                Err(e) => WebResearchCallOutcome { dispatched: false, blocked: true, output: format!("web_research_spawn error: {e}") },
            }
        }
        "web_research_send" => {
            let rid = v.get("research_id").and_then(Value::as_str).unwrap_or("").trim();
            if !rid.is_empty() && let Err(e) = mgr.check_send_target(rid) {
                let obj = v.get("objective").and_then(Value::as_str).unwrap_or("");
                return Some(WebResearchCallOutcome { dispatched: false, blocked: true, output: record_stage1_block(llm, agent, "web_research_send", "invalid_research_target", format!("Blocked [invalid_research_target]: {e}"), obj).feedback });
            }
            let verdict = guard_web_research_send(agent, config, llm, gctx, &v).await;
            if !verdict.passed { return Some(WebResearchCallOutcome { dispatched: false, blocked: true, output: verdict.feedback }); }
            let Ok(pkt) = FollowUpPacket::parse_and_validate_stage1(&v) else {
                return Some(WebResearchCallOutcome { dispatched: false, blocked: true, output: "Invalid FollowUpPacket".into() });
            };
            match mgr.send_packet_with_extra_prohibitions(rid, &pkt, caller, &gctx.active_prohibitions()) {
                Ok(out) => WebResearchCallOutcome { dispatched: true, blocked: false, output: out },
                Err(e) => WebResearchCallOutcome { dispatched: false, blocked: true, output: format!("web_research_send error: {e}") },
            }
        }
        _ => {
            let rid = v.get("research_id").and_then(Value::as_str).unwrap_or("").trim();
            if !rid.is_empty() && !mgr.has_slot(rid) {
                return Some(WebResearchCallOutcome { dispatched: false, blocked: true, output: record_stage1_block(llm, agent, "web_research_kill", "unknown_research_id", format!("Blocked [unknown_research_id]: not found: {rid}"), rid).feedback });
            }
            let verdict = guard_web_research_kill(agent, llm, rid);
            if !verdict.passed { return Some(WebResearchCallOutcome { dispatched: false, blocked: true, output: verdict.feedback }); }
            WebResearchCallOutcome { dispatched: false, blocked: false, output: mgr.kill(rid) }
        }
    })
}

pub fn parent_web_research_tools(include_prohibitions: bool) -> Vec<ToolDefinition> {
    let mut send_props = followup_schema_properties();
    send_props.insert("research_id".into(), json!({ "type": "string", "description": "Completed research ID (e.g. wr-1)." }));
    let mut send_req = vec!["research_id"];
    send_req.extend_from_slice(FOLLOWUP_REQUIRED_KEYS);
    vec![
        ToolDefinition::function("web_research_spawn", "Spawn async WebResearchAgent for public-web lookup (sees ONLY what you pass; workers inherit active task bans).", delegation_lookup_schema_for(Entity::WebResearchAgent, include_prohibitions)),
        ToolDefinition::function("web_research_send", "Send a follow-up question to a completed research thread.", json!({
            "type": "object",
            "properties": Value::Object(send_props),
            "required": send_req,
            "additionalProperties": false
        })),
        ToolDefinition::function("web_research_kill", "Cancel a running research worker.", json!({
            "type": "object",
            "properties": { "research_id": { "type": "string", "description": "Running research ID (e.g. wr-1)." } },
            "required": ["research_id"], "additionalProperties": false
        })),
    ]
}
