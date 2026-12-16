use crate::{
    config::MochiConfig,
    exa::ALL_SEARCH_CATEGORIES,
    llm::{LlmClient, ResponseItem, ResponseRequest, ToolChoice},
    openai_types::ToolDefinition,
    prompts::{extract_json_value, reactive_tool_execution_rule, ste100_style_rule},
    protocol::{
        DelegationPacket, FollowUpPacket, delegation_packet_schema, followup_delta_schema,
        is_placeholder_sentinel, is_schema_echo,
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
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Instant,
};
use tokio::{
    sync::{Mutex, Semaphore, mpsc},
    task::JoinHandle,
};

const MAX_CONCURRENT_WORKERS: usize = 6;
const MAX_THREADS_IN_RAM: usize = 16;

pub fn is_web_research_tool(name: &str) -> bool {
    matches!(name, "web_research_spawn" | "web_research_send" | "web_research_kill")
}

pub async fn sleep_until_next_result(mgr: &mut WebResearchManager) -> Option<ResearchNotification> {
    if mgr.active_count() == 0 {
        return mgr.drain_completed().into_iter().next();
    }
    mgr.wait_for_next().await
}

/// Shared low-RAM web toolkit (RustXNG search + local Readability fetch) shared across all agents.
#[derive(Clone)]
pub struct WebToolkit {
    pub search: Arc<RustXngClient>,
    pub fetch: Arc<WebFetcher>,
}

impl WebToolkit {
    pub fn new(data_dir: PathBuf, port: u16, external_url: Option<String>) -> Self {
        Self {
            search: Arc::new(RustXngClient::new(data_dir, port, external_url)),
            fetch: Arc::new(WebFetcher::default()),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ResearchNotification {
    pub research_id: String,
    pub ok: bool,
    pub report: String,
}

#[derive(Default)]
struct WorkerGuardState {
    contract_toml: String,
    queries_run: Vec<String>,
    urls_fetched: Vec<String>,
}

struct WorkerSlot {
    handle: Option<JoinHandle<()>>,
    history: Arc<Mutex<Vec<ResponseItem>>>,
    guard_state: Arc<Mutex<WorkerGuardState>>,
    running: Arc<std::sync::atomic::AtomicBool>,
    plan_norm: String,
}

/// Parent-owned async manager for spawning, messaging, killing, and auto-receiving WebResearchAgent tasks.
pub struct WebResearchManager {
    config: MochiConfig,
    llm: Arc<dyn LlmClient>,
    model: String,
    toolkit: WebToolkit,
    spill_dir: Option<PathBuf>,
    session_prefix: String,
    max_steps: usize,
    sem: Arc<Semaphore>,
    next_id: AtomicUsize,
    slots: HashMap<String, WorkerSlot>,
    lru_order: VecDeque<String>,
    tx: mpsc::UnboundedSender<ResearchNotification>,
    rx: mpsc::UnboundedReceiver<ResearchNotification>,
}

impl WebResearchManager {
    pub fn new(llm: Arc<dyn LlmClient>, model: String, toolkit: WebToolkit, spill_dir: Option<PathBuf>) -> Self {
        let (tx, rx) = mpsc::unbounded_channel();
        Self {
            config: MochiConfig::for_workspace("."),
            llm,
            model,
            toolkit,
            spill_dir,
            session_prefix: "mochi:global:default:web_research:worker".into(),
            max_steps: 0,
            sem: Arc::new(Semaphore::new(MAX_CONCURRENT_WORKERS)),
            next_id: AtomicUsize::new(1),
            slots: HashMap::new(),
            lru_order: VecDeque::new(),
            tx,
            rx,
        }
    }

    pub fn with_config(mut self, config: MochiConfig) -> Self {
        self.config = config;
        self
    }

    pub fn with_session_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.session_prefix = prefix.into();
        self
    }

    pub fn with_max_steps(mut self, max_steps: usize) -> Self {
        self.max_steps = max_steps;
        self
    }

    pub fn active_count(&self) -> usize {
        self.slots.values().filter(|s| s.running.load(Ordering::Relaxed)).count()
    }

    fn normalize_objective(objective: &str) -> String {
        objective
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_ascii_lowercase()
    }

    pub fn check_duplicate_objective(&self, objective: &str) -> Option<String> {
        let plan_norm = Self::normalize_objective(objective);
        if plan_norm.is_empty() {
            return None;
        }
        let (existing_id, slot) = self.slots.iter().find(|(_, s)| s.plan_norm == plan_norm)?;
        if slot.running.load(Ordering::Relaxed) {
            Some(format!(
                "duplicate: research '{existing_id}' is already running for this objective; end your turn with NO tool calls to sleep until its report arrives"
            ))
        } else {
            Some(format!(
                "duplicate: research '{existing_id}' already completed for this objective; reuse its delivered report or call `web_research_send` with a new FollowUpPacket"
            ))
        }
    }

    pub fn check_send_target(&self, research_id: &str) -> Result<()> {
        let slot = self.slots.get(research_id).ok_or_else(|| anyhow!("unknown research_id '{research_id}'"))?;
        if slot.running.load(Ordering::Relaxed) {
            return Err(anyhow!(
                "research '{research_id}' is still running; end your turn with NO tool calls to sleep until its report arrives (never poll), or call `web_research_kill` to stop it"
            ));
        }
        Ok(())
    }

    pub fn spawn_packet(&mut self, pkt: &DelegationPacket) -> Result<String> {
        let toml_text = pkt.to_toml_string()?;
        if let Some(dup_msg) = self.check_duplicate_objective(&pkt.mission.objective) {
            return Err(anyhow!("{dup_msg}"));
        }
        let plan_norm = Self::normalize_objective(&pkt.mission.objective);
        let id = format!("wr-{}", self.next_id.fetch_add(1, Ordering::Relaxed));
        let prompt = format!("DELEGATION PACKET (TOML):\n```toml\n{toml_text}```");
        let history = Arc::new(Mutex::new(vec![ResponseItem::user(prompt)]));
        let guard_state = Arc::new(Mutex::new(WorkerGuardState {
            contract_toml: toml_text,
            ..Default::default()
        }));
        let running = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let handle = self.launch_worker(id.clone(), Arc::clone(&history), Arc::clone(&guard_state), Arc::clone(&running));
        self.slots.insert(
            id.clone(),
            WorkerSlot { handle: Some(handle), history, guard_state, running, plan_norm },
        );
        self.touch_lru(&id);
        Ok(id)
    }

    pub fn send_packet(&mut self, research_id: &str, pkt: &FollowUpPacket) -> Result<String> {
        self.check_send_target(research_id)?;
        let slot = self.slots.get_mut(research_id).ok_or_else(|| anyhow!("unknown research_id '{research_id}'"))?;
        let delta_toml = pkt.to_toml_string()?;
        let msg = format!("FOLLOW-UP DELTA (TOML):\n```toml\n{delta_toml}```");
        let ctx = WorkerCtx {
            config: self.config.clone(),
            rid: research_id.to_string(),
            session_id: format!("{}-{research_id}", self.session_prefix),
            llm: Arc::clone(&self.llm),
            model: self.model.clone(),
            tk: self.toolkit.clone(),
            max_steps: self.max_steps,
            sem: Arc::clone(&self.sem),
            history: Arc::clone(&slot.history),
            guard_state: Arc::clone(&slot.guard_state),
            running: Arc::clone(&slot.running),
            tx: self.tx.clone(),
            spill_dir: self.spill_dir.clone(),
        };
        ctx.running.store(true, Ordering::Relaxed);
        slot.handle = Some(tokio::spawn(async move {
            ctx.history.lock().await.push(ResponseItem::user(msg));
            ctx.guard_state.lock().await.contract_toml.push_str(&format!("\n# Follow-up delta\n{delta_toml}"));
            run_worker_task(ctx).await;
        }));
        self.touch_lru(research_id);
        Ok(format!("ok ({research_id})"))
    }

    pub fn has_slot(&self, research_id: &str) -> bool {
        self.slots.contains_key(research_id)
    }

    pub fn kill(&mut self, research_id: &str) -> String {
        if let Some(mut slot) = self.slots.remove(research_id) {
            if let Some(h) = slot.handle.take() {
                h.abort();
            }
            slot.running.store(false, Ordering::Relaxed);
            self.lru_order.retain(|x| x != research_id);
            format!("ok (killed {research_id})")
        } else {
            format!("not found: {research_id}")
        }
    }

    pub fn drain_completed(&mut self) -> Vec<ResearchNotification> {
        let mut out = Vec::new();
        while let Ok(n) = self.rx.try_recv() {
            out.push(n);
        }
        self.evict_old_completed();
        out
    }

    pub async fn wait_for_next(&mut self) -> Option<ResearchNotification> {
        if let Ok(n) = self.rx.try_recv() {
            self.evict_old_completed();
            return Some(n);
        }
        if self.active_count() == 0 {
            return None;
        }
        let n = self.rx.recv().await;
        self.evict_old_completed();
        n
    }

    pub fn kill_all(&mut self) {
        for (_, mut slot) in self.slots.drain() {
            if let Some(h) = slot.handle.take() {
                h.abort();
            }
        }
        self.lru_order.clear();
    }

    fn touch_lru(&mut self, id: &str) {
        self.lru_order.retain(|x| x != id);
        self.lru_order.push_back(id.to_string());
        self.evict_old_completed();
    }

    fn evict_old_completed(&mut self) {
        while self.slots.len() > MAX_THREADS_IN_RAM {
            let Some(pos) = self
                .lru_order
                .iter()
                .position(|id| self.slots.get(id).is_some_and(|s| !s.running.load(Ordering::Relaxed)))
            else {
                break;
            };
            if let Some(id) = self.lru_order.remove(pos) {
                self.slots.remove(&id);
            }
        }
    }

    fn launch_worker(
        &self,
        rid: String,
        history: Arc<Mutex<Vec<ResponseItem>>>,
        guard_state: Arc<Mutex<WorkerGuardState>>,
        running: Arc<std::sync::atomic::AtomicBool>,
    ) -> JoinHandle<()> {
        let session_id = format!("{}-{rid}", self.session_prefix);
        let ctx = WorkerCtx {
            config: self.config.clone(),
            rid,
            session_id,
            llm: Arc::clone(&self.llm),
            model: self.model.clone(),
            tk: self.toolkit.clone(),
            max_steps: self.max_steps,
            sem: Arc::clone(&self.sem),
            history,
            guard_state,
            running,
            tx: self.tx.clone(),
            spill_dir: self.spill_dir.clone(),
        };
        tokio::spawn(async move {
            run_worker_task(ctx).await;
        })
    }
}

impl Drop for WebResearchManager {
    fn drop(&mut self) {
        self.kill_all();
    }
}

struct WorkerCtx {
    config: MochiConfig,
    rid: String,
    session_id: String,
    llm: Arc<dyn LlmClient>,
    model: String,
    tk: WebToolkit,
    max_steps: usize,
    sem: Arc<Semaphore>,
    history: Arc<Mutex<Vec<ResponseItem>>>,
    guard_state: Arc<Mutex<WorkerGuardState>>,
    running: Arc<std::sync::atomic::AtomicBool>,
    tx: mpsc::UnboundedSender<ResearchNotification>,
    spill_dir: Option<PathBuf>,
}

struct WorkerPanicGuard {
    rid: String,
    running: Arc<std::sync::atomic::AtomicBool>,
    tx: mpsc::UnboundedSender<ResearchNotification>,
    delivered: bool,
}

impl Drop for WorkerPanicGuard {
    fn drop(&mut self) {
        self.running.store(false, Ordering::Relaxed);
        if !self.delivered {
            let _ = self.tx.send(ResearchNotification {
                research_id: self.rid.clone(),
                ok: false,
                report: "Research worker terminated unexpectedly.".into(),
            });
        }
    }
}

async fn run_worker_task(ctx: WorkerCtx) {
    let mut guard = WorkerPanicGuard {
        rid: ctx.rid.clone(),
        running: Arc::clone(&ctx.running),
        tx: ctx.tx.clone(),
        delivered: false,
    };
    let _permit = match ctx.sem.acquire_owned().await {
        Ok(p) => p,
        Err(_) => return,
    };
    let res = execute_worker_loop(
        &ctx.config,
        &ctx.llm,
        &ctx.model,
        &ctx.session_id,
        &ctx.tk,
        ctx.max_steps,
        &ctx.history,
        &ctx.guard_state,
    )
    .await;
    if let Some(dir) = &ctx.spill_dir {
        let _ = spill_history_to_disk(dir, &ctx.rid, &ctx.history.lock().await);
    }
    ctx.running.store(false, Ordering::Relaxed);
    let notif = match res {
        Ok(report) => ResearchNotification { research_id: ctx.rid, ok: true, report },
        Err(e) => ResearchNotification { research_id: ctx.rid, ok: false, report: format!("Research error: {e}") },
    };
    let _ = ctx.tx.send(notif);
    guard.delivered = true;
}

#[allow(clippy::too_many_arguments)]
async fn execute_worker_loop(
    config: &MochiConfig,
    llm: &Arc<dyn LlmClient>,
    model: &str,
    session_id: &str,
    tk: &WebToolkit,
    max_steps: usize,
    history: &Arc<Mutex<Vec<ResponseItem>>>,
    guard_state: &Arc<Mutex<WorkerGuardState>>,
) -> Result<String> {
    let tools = worker_web_tools();
    let exec_rule = reactive_tool_execution_rule(false, true);
    let style = ste100_style_rule(80, None);
    let instructions = format!(
        "You are Mochi's public-web extraction worker. You have ONLY public `web_search` and `web_fetch` (zero local file access). Follow the TOML DelegationPacket strictly, obey every rule in `boundaries.prohibitions`, dig past marketing copy to primary sources/issues/benchmarks, and deliver a complete cited report matching `acceptance.expected_output` (caller cannot see your search history). Keep queries and fetches token-efficient.\n\
         {exec_rule}\n\
         {style}"
    );
    let step_limit = if max_steps == 0 { usize::MAX } else { max_steps };
    for _ in 0..step_limit {
        let snap = history.lock().await.clone();
        let resp = llm
            .respond(
                ResponseRequest::new(model, &snap)
                    .with_instructions(&instructions)
                    .with_tools(&tools, ToolChoice::Auto)
                    .with_session_id(session_id),
            )
            .await?;
        history.lock().await.extend(resp.output.clone());
        let calls: Vec<(String, String, String)> = resp
            .function_calls()
            .into_iter()
            .map(|(c, n, a)| (c.to_string(), n.to_string(), a.to_string()))
            .collect();
        if calls.is_empty() {
            let txt = resp.output_text().trim().to_string();
            return Ok(if txt.is_empty() { "No facts extracted.".into() } else { txt });
        }
        // Snapshot worker guard state once, then guard & execute all batched calls in parallel!
        let (contract_toml, already_q, already_u) = {
            let gs = guard_state.lock().await;
            (gs.contract_toml.clone(), gs.queries_run.clone(), gs.urls_fetched.clone())
        };
        let gctx = GuardContext {
            agent: GuardAgent::WebResearchAgent.as_str().into(),
            contract_toml,
            ..Default::default()
        };
        let futs = calls.into_iter().map(|(cid, name, args)| {
            let tk_c = tk.clone();
            let cfg_c = config.clone();
            let llm_c = Arc::clone(llm);
            let ctx_c = gctx.clone();
            let aq = already_q.clone();
            let au = already_u.clone();
            async move {
                let (out, ran_q, ran_urls) =
                    run_worker_tool_guarded(&cfg_c, llm_c.as_ref(), &ctx_c, &tk_c, &cid, &name, &args, &aq, &au).await;
                (cid, out, ran_q, ran_urls)
            }
        });
        let results = join_all(futs).await;
        let mut h_guard = history.lock().await;
        let mut gs_guard = guard_state.lock().await;
        for (cid, out, ran_q, ran_urls) in results {
            if let Some(q) = ran_q {
                gs_guard.queries_run.push(q);
            }
            gs_guard.urls_fetched.extend(ran_urls);
            h_guard.push(ResponseItem::function_call_output(cid, out));
        }
    }
    let mut snap = history.lock().await.clone();
    snap.push(ResponseItem::user("Step budget reached. Synthesize ONLY the verified facts and source URLs already fetched."));
    let final_resp = llm
        .respond(
            ResponseRequest::new(model, &snap)
                .with_instructions(&instructions)
                .with_tools(&tools, ToolChoice::None)
                .with_session_id(session_id),
        )
        .await?;
    Ok(final_resp.output_text().trim().to_string())
}

#[allow(clippy::too_many_arguments)]
async fn run_worker_tool_guarded(
    config: &MochiConfig,
    llm: &dyn LlmClient,
    gctx: &GuardContext,
    tk: &WebToolkit,
    call_id: &str,
    name: &str,
    args: &str,
    already_q: &[String],
    already_u: &[String],
) -> (String, Option<String>, Vec<String>) {
    let Ok(v) = extract_json_value(args) else {
        return (format!("Invalid JSON args for {name}"), None, Vec::new());
    };
    let t0 = Instant::now();
    match name {
        "web_search" => {
            let q = v.get("query").and_then(|x| x.as_str()).unwrap_or("");
            let reason = v.get("reason").and_then(|x| x.as_str()).unwrap_or("");
            let verdict = guard_web_search(config, llm, gctx, q, reason, already_q).await;
            if !verdict.passed {
                return (verdict.feedback, None, Vec::new());
            }
            let opts = SearchOptions {
                category: v.get("category").and_then(|x| x.as_str()),
                limit: v.get("limit").and_then(|x| x.as_u64()).map(|n| n as usize).unwrap_or(8),
                fresh: v.get("fresh").and_then(|x| x.as_bool()).unwrap_or(false),
                location: v.get("location").and_then(|x| x.as_str()),
                language: v.get("language").and_then(|x| x.as_str()),
                page: v.get("page").and_then(|x| x.as_u64()).map(|n| n as usize),
            };
            let (ok, out) = match tk.search.search_full(q, opts).await {
                Ok(r) => (true, r.format_compact()),
                Err(e) => (false, format!("web_search error: {e}")),
            };
            system_log::emit(config.project_id.as_deref(), config.conversation_id.as_deref(), SystemEventKind::ToolExec {
                agent: GuardAgent::WebResearchAgent.as_str().into(),
                tool: "web_search".into(),
                call_id: call_id.into(),
                ok,
                duration_ms: t0.elapsed().as_millis() as u64,
                out_chars: out.len(),
                withheld_budget: false,
            });
            (out, Some(q.trim().to_string()), Vec::new())
        }
        "web_fetch" => {
            let reason = v.get("reason").and_then(|x| x.as_str()).unwrap_or("");
            let mut target_urls: Vec<String> = v
                .get("urls")
                .and_then(|x| x.as_array())
                .map(|a| a.iter().filter_map(|u| u.as_str().map(str::to_string)).take(10).collect())
                .unwrap_or_default();
            if target_urls.is_empty()
                && let Some(u) = v.get("url").and_then(|x| x.as_str()).map(str::trim)
                && !u.is_empty()
            {
                target_urls.push(u.to_string());
            }
            let verdict = guard_web_fetch(config, llm, gctx, &target_urls, reason, already_u).await;
            if !verdict.passed {
                return (verdict.feedback, None, Vec::new());
            }
            let opts = FetchOptions {
                format: TinyFetchFormat::parse(v.get("format").and_then(|x| x.as_str())),
                render: v.get("render").and_then(|x| x.as_bool()).unwrap_or(false),
            };
            let out = if target_urls.len() > 1 {
                let res = tk.fetch.fetch_batch(&target_urls, opts).await;
                res.into_iter()
                    .enumerate()
                    .map(|(i, r)| match r {
                        Ok(p) => p.format_compact(),
                        Err(e) => format!("URL[{}] ({}) error: {e}", i + 1, target_urls.get(i).map(String::as_str).unwrap_or("")),
                    })
                    .collect::<Vec<_>>()
                    .join("\n\n---\n\n")
            } else {
                match tk.fetch.fetch_with_options(&target_urls[0], opts).await {
                    Ok(p) => p.format_compact(),
                    Err(e) => format!("web_fetch error: {e}"),
                }
            };
            system_log::emit(config.project_id.as_deref(), config.conversation_id.as_deref(), SystemEventKind::ToolExec {
                agent: GuardAgent::WebResearchAgent.as_str().into(),
                tool: "web_fetch".into(),
                call_id: call_id.into(),
                ok: !out.starts_with("web_fetch error:"),
                duration_ms: t0.elapsed().as_millis() as u64,
                out_chars: out.len(),
                withheld_budget: false,
            });
            (out, None, target_urls)
        }
        other => (format!("Unknown tool '{other}'"), None, Vec::new()),
    }
}

fn spill_history_to_disk(dir: &PathBuf, rid: &str, items: &[ResponseItem]) -> Result<()> {
    fs::create_dir_all(dir)?;
    let mut f = OpenOptions::new().create(true).truncate(true).write(true).open(dir.join(format!("{rid}.jsonl")))?;
    for item in items {
        writeln!(f, "{}", serde_json::to_string(item)?)?;
    }
    Ok(())
}

pub fn worker_web_tools() -> Vec<ToolDefinition> {
    vec![
        ToolDefinition::function(
            "web_search",
            "Search the public web with optional category, location, language, pagination, and freshness.",
            json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Focused public search query." },
                    "reason": { "type": "string", "description": "Why this query advances mission.objective." },
                    "category": { "type": "string", "enum": ALL_SEARCH_CATEGORIES, "description": "Optional search category." },
                    "fresh": { "type": "boolean", "description": "True only for breaking/live info or after stale miss." },
                    "location": { "type": "string", "description": "Optional country/region hint (e.g. US, GB, JP)." },
                    "language": { "type": "string", "description": "Optional language code (e.g. en, de, ja)." },
                    "page": { "type": "integer", "minimum": 0, "maximum": 10, "description": "Optional pagination offset (0-10)." },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 10, "description": "Max results (default 8)." }
                },
                "required": ["query", "reason"],
                "additionalProperties": false
            }),
        ),
        ToolDefinition::function(
            "web_fetch",
            "Fetch 1 URL (`url`) or up to 10 URLs (`urls`) in parallel.",
            json!({
                "type": "object",
                "properties": {
                    "url": { "type": "string", "description": "Single primary source URL to fetch." },
                    "urls": { "type": "array", "items": { "type": "string" }, "maxItems": 10, "description": "Up to 10 primary source URLs." },
                    "reason": { "type": "string", "description": "Why these primary source URLs answer mission.objective." },
                    "format": { "type": "string", "enum": ["markdown", "html", "json"], "description": "Output format (default markdown)." },
                    "render": { "type": "boolean", "description": "Force browser rendering (default false)." }
                },
                "required": ["reason"],
                "additionalProperties": false
            }),
        ),
    ]
}

/// Guarded handler for `web_research_spawn` / `web_research_send` / `web_research_kill`.
/// Returns `Some((dispatched_ok, output))` where `dispatched_ok` is `true` only when a spawn or
/// follow-up actually started work (so blocked/duplicate/polling errors never trigger auto-sleep).
pub async fn handle_web_research_call_guarded(
    agent: GuardAgent,
    config: &MochiConfig,
    llm: &dyn LlmClient,
    gctx: &GuardContext,
    mgr: &mut WebResearchManager,
    name: &str,
    args: &str,
) -> Option<(bool, String)> {
    if !is_web_research_tool(name) {
        return None;
    }
    let Ok(v) = extract_json_value(args) else {
        return Some((false, format!("Invalid JSON args for {name}")));
    };
    Some(match name {
        "web_research_spawn" => {
            // Stage-1 0ms duplicate objective check BEFORE spending a Stage-2 Decision API call.
            if let Some(obj) = v.pointer("/mission/objective").and_then(Value::as_str)
                && !is_placeholder_sentinel(obj)
                && !is_schema_echo(obj)
                && let Some(dup_msg) = mgr.check_duplicate_objective(obj)
            {
                let why = v.pointer("/mission/why").and_then(Value::as_str).unwrap_or("");
                let verdict = record_stage1_block(
                    llm,
                    agent,
                    "web_research_spawn",
                    "duplicate_objective",
                    format!("Blocked [duplicate_objective]: {dup_msg}"),
                    why,
                );
                return Some((false, verdict.feedback));
            }
            let verdict = guard_web_research_spawn(agent, config, llm, gctx, &v).await;
            if !verdict.passed {
                return Some((false, verdict.feedback));
            }
            let Ok(pkt) = DelegationPacket::parse_and_validate_stage1(&v) else {
                return Some((false, "Invalid DelegationPacket".into()));
            };
            match mgr.spawn_packet(&pkt) {
                Ok(id) => (true, format!("ok ({id})")),
                Err(e) => (false, format!("web_research_spawn error: {e}")),
            }
        }
        "web_research_send" => {
            // Stage-1 0ms target validation BEFORE spending a Stage-2 Decision API call.
            let rid = v.get("research_id").and_then(|x| x.as_str()).unwrap_or("").trim();
            if !rid.is_empty()
                && let Err(e) = mgr.check_send_target(rid)
            {
                let why = v
                    .pointer("/delta/rationale")
                    .or_else(|| v.get("rationale"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let verdict = record_stage1_block(
                    llm,
                    agent,
                    "web_research_send",
                    "invalid_research_target",
                    format!("Blocked [invalid_research_target]: {e}"),
                    why,
                );
                return Some((false, verdict.feedback));
            }
            let verdict = guard_web_research_send(agent, config, llm, gctx, &v).await;
            if !verdict.passed {
                return Some((false, verdict.feedback));
            }
            let Ok(pkt) = FollowUpPacket::parse_and_validate_stage1(&v) else {
                return Some((false, "Invalid FollowUpPacket".into()));
            };
            match mgr.send_packet(rid, &pkt) {
                Ok(out) => (true, out),
                Err(e) => (false, format!("web_research_send error: {e}")),
            }
        }
        _ => {
            let rid = v.get("research_id").and_then(|x| x.as_str()).unwrap_or("").trim();
            let reason = v.get("reason").and_then(|x| x.as_str()).unwrap_or("");
            if !rid.is_empty() && !mgr.has_slot(rid) {
                let verdict = record_stage1_block(
                    llm,
                    agent,
                    "web_research_kill",
                    "unknown_research_id",
                    format!("Blocked [unknown_research_id]: not found: {rid}"),
                    reason,
                );
                return Some((false, verdict.feedback));
            }
            let verdict = guard_web_research_kill(agent, config, llm, gctx, rid, reason).await;
            if !verdict.passed {
                return Some((false, verdict.feedback));
            }
            (false, mgr.kill(rid))
        }
    })
}

pub fn parent_web_research_tools() -> Vec<ToolDefinition> {
    vec![
        ToolDefinition::function(
            "web_research_spawn",
            "Spawn an async public-web research worker with a self-contained DelegationPacket. Worker sees ONLY what you pass.",
            delegation_packet_schema(),
        ),
        ToolDefinition::function(
            "web_research_send",
            "Send a FollowUpPacket delta to a completed research thread for a concrete new gap.",
            json!({
                "type": "object",
                "properties": {
                    "research_id": { "type": "string", "description": "Completed research worker ID (e.g. wr-1)." },
                    "delta": followup_delta_schema()
                },
                "required": ["research_id", "delta"],
                "additionalProperties": false
            }),
        ),
        ToolDefinition::function(
            "web_research_kill",
            "Cancel a running research worker that is superseded or off-track.",
            json!({
                "type": "object",
                "properties": {
                    "research_id": { "type": "string", "description": "Running research worker ID (e.g. wr-1)." },
                    "reason": { "type": "string", "description": "Why this worker is superseded or no longer needed." }
                },
                "required": ["research_id", "reason"],
                "additionalProperties": false
            }),
        ),
    ]
}
