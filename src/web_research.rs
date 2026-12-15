use crate::{
    exa::ALL_SEARCH_CATEGORIES, llm::{LlmClient, ResponseItem, ResponseRequest, ToolChoice},
    openai_types::ToolDefinition, prompts::{extract_json_value, reactive_tool_execution_rule, ste100_style_rule},
    tinyfish::TinyFetchFormat,
    web_fetch::{FetchOptions, WebFetcher},
    web_search::{RustXngClient, SearchOptions},
};
use anyhow::{Result, anyhow};
use serde_json::json;
use std::{collections::{HashMap, VecDeque}, fs::{self, OpenOptions}, io::Write, path::PathBuf, sync::{Arc, atomic::{AtomicUsize, Ordering}}};
use tokio::{sync::{Mutex, Semaphore, mpsc}, task::JoinHandle};

const MAX_CONCURRENT_WORKERS: usize = 6;
const MAX_THREADS_IN_RAM: usize = 16;

pub fn is_web_research_tool(name: &str) -> bool {
    matches!(name, "web_research_spawn" | "web_research_send" | "web_research_kill")
}

/// Puts the calling agent to sleep until the next in-flight background web research completes,
/// waking immediately on the first result or worker error (zero arbitrary wall-clock cap;
/// workers already bound steps and HTTP timeouts and use a panic-safe Drop guard).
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
        Self { search: Arc::new(RustXngClient::new(data_dir, port, external_url)), fetch: Arc::new(WebFetcher::default()) }
    }
}

#[derive(Debug, Clone)]
pub struct ResearchNotification {
    pub research_id: String, pub ok: bool, pub report: String,
}

struct WorkerSlot {
    handle: Option<JoinHandle<()>>,
    history: Arc<Mutex<Vec<ResponseItem>>>,
    running: Arc<std::sync::atomic::AtomicBool>,
    plan_norm: String,
}

/// Parent-owned async manager for spawning, messaging, killing, and auto-receiving cheap WebResearchAgent tasks.
pub struct WebResearchManager {
    llm: Arc<dyn LlmClient>, model: String, toolkit: WebToolkit, spill_dir: Option<PathBuf>, session_prefix: String,
    max_steps: usize, sem: Arc<Semaphore>, next_id: AtomicUsize, slots: HashMap<String, WorkerSlot>,
    lru_order: VecDeque<String>, tx: mpsc::UnboundedSender<ResearchNotification>, rx: mpsc::UnboundedReceiver<ResearchNotification>,
}

impl WebResearchManager {
    pub fn new(llm: Arc<dyn LlmClient>, model: String, toolkit: WebToolkit, spill_dir: Option<PathBuf>) -> Self {
        let (tx, rx) = mpsc::unbounded_channel();
        Self { llm, model, toolkit, spill_dir, session_prefix: "mochi:global:default:web_research:worker".into(), max_steps: 0, sem: Arc::new(Semaphore::new(MAX_CONCURRENT_WORKERS)), next_id: AtomicUsize::new(1), slots: HashMap::new(), lru_order: VecDeque::new(), tx, rx }
    }
    pub fn with_session_prefix(mut self, prefix: impl Into<String>) -> Self { self.session_prefix = prefix.into(); self }
    pub fn with_max_steps(mut self, max_steps: usize) -> Self { self.max_steps = max_steps; self }
    pub fn active_count(&self) -> usize { self.slots.values().filter(|s| s.running.load(Ordering::Relaxed)).count() }

    pub fn spawn(&mut self, plan: &str, report_format: &str) -> Result<String> {
        let plan_norm = plan.split_whitespace().collect::<Vec<_>>().join(" ").to_ascii_lowercase();
        if let Some((existing_id, slot)) = self
            .slots
            .iter()
            .find(|(_, s)| s.plan_norm == plan_norm)
        {
            if slot.running.load(Ordering::Relaxed) {
                return Err(anyhow!(
                    "duplicate: research '{existing_id}' is already running for this plan; end your turn with NO tool calls to sleep until its report arrives"
                ));
            }
            return Err(anyhow!(
                "duplicate: research '{existing_id}' already completed for this plan; reuse its delivered report or call `web_research_send(\"{existing_id}\", ...)` with a specific new follow-up question"
            ));
        }
        let id = format!("wr-{}", self.next_id.fetch_add(1, Ordering::Relaxed));
        let prompt = format!("SEARCH PLAN:\n{plan}\n\nREQUIRED REPORT FORMAT & PURPOSE:\n{report_format}");
        let history = Arc::new(Mutex::new(vec![ResponseItem::user(prompt)]));
        let running = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let handle = self.launch_worker(id.clone(), Arc::clone(&history), Arc::clone(&running));
        self.slots.insert(id.clone(), WorkerSlot { handle: Some(handle), history, running, plan_norm });
        self.touch_lru(&id);
        Ok(id)
    }

    pub fn send(&mut self, research_id: &str, message: &str) -> Result<String> {
        let slot = self.slots.get_mut(research_id).ok_or_else(|| anyhow!("unknown research_id '{research_id}'"))?;
        if slot.running.load(Ordering::Relaxed) {
            return Err(anyhow!("research '{research_id}' is still running; end your turn with NO tool calls to sleep until its report arrives (never poll), or call `web_research_kill` to stop it"));
        }
        let ctx = WorkerCtx {
            rid: research_id.to_string(), session_id: format!("{}-{research_id}", self.session_prefix), llm: Arc::clone(&self.llm), model: self.model.clone(),
            tk: self.toolkit.clone(), max_steps: self.max_steps, sem: Arc::clone(&self.sem), history: Arc::clone(&slot.history),
            running: Arc::clone(&slot.running), tx: self.tx.clone(), spill_dir: self.spill_dir.clone(),
        };
        ctx.running.store(true, Ordering::Relaxed);
        let msg = message.to_string();
        slot.handle = Some(tokio::spawn(async move {
            ctx.history.lock().await.push(ResponseItem::user(msg));
            run_worker_task(ctx).await;
        }));
        self.touch_lru(research_id);
        Ok(format!("ok ({research_id})"))
    }

    pub fn kill(&mut self, research_id: &str) -> String {
        if let Some(mut slot) = self.slots.remove(research_id) {
            if let Some(h) = slot.handle.take() { h.abort(); }
            slot.running.store(false, Ordering::Relaxed);
            self.lru_order.retain(|x| x != research_id);
            format!("ok (killed {research_id})")
        } else { format!("not found: {research_id}") }
    }

    pub fn drain_completed(&mut self) -> Vec<ResearchNotification> {
        let mut out = Vec::new();
        while let Ok(n) = self.rx.try_recv() { out.push(n); }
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
            let Some(pos) = self.lru_order.iter().position(|id| self.slots.get(id).is_some_and(|s| !s.running.load(Ordering::Relaxed))) else { break; };
            if let Some(id) = self.lru_order.remove(pos) { self.slots.remove(&id); }
        }
    }

    fn launch_worker(&self, rid: String, history: Arc<Mutex<Vec<ResponseItem>>>, running: Arc<std::sync::atomic::AtomicBool>) -> JoinHandle<()> {
        let session_id = format!("{}-{rid}", self.session_prefix);
        let ctx = WorkerCtx { rid, session_id, llm: Arc::clone(&self.llm), model: self.model.clone(), tk: self.toolkit.clone(), max_steps: self.max_steps, sem: Arc::clone(&self.sem), history, running, tx: self.tx.clone(), spill_dir: self.spill_dir.clone() };
        tokio::spawn(async move { run_worker_task(ctx).await; })
    }
}

impl Drop for WebResearchManager { fn drop(&mut self) { self.kill_all(); } }

struct WorkerCtx {
    rid: String, session_id: String, llm: Arc<dyn LlmClient>, model: String, tk: WebToolkit, max_steps: usize, sem: Arc<Semaphore>,
    history: Arc<Mutex<Vec<ResponseItem>>>, running: Arc<std::sync::atomic::AtomicBool>,
    tx: mpsc::UnboundedSender<ResearchNotification>, spill_dir: Option<PathBuf>,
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
    let _permit = match ctx.sem.acquire_owned().await { Ok(p) => p, Err(_) => return };
    let res = execute_worker_loop(&ctx.llm, &ctx.model, &ctx.session_id, &ctx.tk, ctx.max_steps, &ctx.history).await;
    if let Some(dir) = &ctx.spill_dir { let _ = spill_history_to_disk(dir, &ctx.rid, &ctx.history.lock().await); }
    ctx.running.store(false, Ordering::Relaxed);
    let notif = match res {
        Ok(report) => ResearchNotification { research_id: ctx.rid, ok: true, report },
        Err(e) => ResearchNotification { research_id: ctx.rid, ok: false, report: format!("Research error: {e}") },
    };
    let _ = ctx.tx.send(notif);
    guard.delivered = true;
}

async fn execute_worker_loop(llm: &Arc<dyn LlmClient>, model: &str, session_id: &str, tk: &WebToolkit, max_steps: usize, history: &Arc<Mutex<Vec<ResponseItem>>>) -> Result<String> {
    let tools = worker_web_tools();
    let exec_rule = reactive_tool_execution_rule(false, true);
    let style = ste100_style_rule(80, None);
    let instructions = format!(
        "You are a fast public-web extraction worker. You have ONLY public `web_search` and `web_fetch`—zero access to local files, repos, or the workspace. If SEARCH PLAN asks you to inspect a local filesystem path (e.g. `/app/...`), stop immediately and reply in 1 sentence that you only search the public web and cannot read local files. Follow SEARCH PLAN and strictly obey every rule, constraint, or forbidden source stated in it. Return ONLY observed facts, quotes, numbers, and source URLs matching REQUIRED REPORT FORMAT. Do not add unverified memory.\n\
         Rules:\n\
         1. Use `web_search` (`category`, `location`, `language`, `page` `0..=10`, `fresh=true` only for breaking/live info or after a stale miss).\n\
         2. Once results give authoritative URLs, call `web_fetch` (single `url` or up to 10 `urls` in one batch). Default `format=\"markdown\"` and `render=false` tries fast direct fetch and auto-escalates JavaScript-rendered pages; set `render=true` for dynamic pages or `format=\"json\"`/`\"html\"` for structured page data. Never fetch a URL or domain barred by SEARCH PLAN.\n\
         3. When evaluating options, libraries, or methods, dig past marketing landing pages: fetch issue trackers, release dates, practitioner discussions, benchmarks, and concrete failure modes or trade-offs.\n\
         4. The caller cannot see your search or fetch history—deliver a complete, self-contained answer so the caller needs no follow-up. Balance depth with speed: finish as soon as sources verify the needed facts instead of wandering. If a fact is absent, state 'Not found in fetched sources.'\n\
         {exec_rule}\n\
         {style}"
    );
    let step_limit = if max_steps == 0 { usize::MAX } else { max_steps };
    for _ in 0..step_limit {
        let snap = history.lock().await.clone();
        let resp = llm.respond(
            ResponseRequest::new(model, &snap).with_instructions(&instructions).with_tools(&tools, ToolChoice::Auto).with_session_id(session_id),
        ).await?;
        history.lock().await.extend(resp.output.clone());
        let calls: Vec<(String, String, String)> = resp.function_calls().into_iter().map(|(c, n, a)| (c.to_string(), n.to_string(), a.to_string())).collect();
        if calls.is_empty() {
            let txt = resp.output_text().trim().to_string();
            return Ok(if txt.is_empty() { "No facts extracted.".into() } else { txt });
        }
        // Execute all batched web_search / web_fetch calls concurrently while preserving call order.
        let mut handles = Vec::with_capacity(calls.len());
        for (cid, name, args) in calls {
            let tk_c = tk.clone();
            handles.push(tokio::spawn(async move {
                let out = run_worker_tool(&tk_c, &name, &args).await;
                (cid, out)
            }));
        }
        let mut h_guard = history.lock().await;
        for h in handles {
            if let Ok((cid, out)) = h.await {
                h_guard.push(ResponseItem::function_call_output(cid, out));
            }
        }
    }
    let mut snap = history.lock().await.clone();
    snap.push(ResponseItem::user("Step budget reached. Synthesize ONLY the facts & source URLs already fetched above."));
    let final_resp = llm.respond(ResponseRequest::new(model, &snap).with_instructions(&instructions).with_tools(&tools, ToolChoice::None).with_session_id(session_id)).await?;
    Ok(final_resp.output_text().trim().to_string())
}

async fn run_worker_tool(tk: &WebToolkit, name: &str, args: &str) -> String {
    let Ok(v) = extract_json_value(args) else { return format!("Invalid JSON args for {name}"); };
    match name {
        "web_search" => {
            let q = v.get("query").and_then(|x| x.as_str()).unwrap_or("");
            let opts = SearchOptions {
                category: v.get("category").and_then(|x| x.as_str()),
                limit: v.get("limit").and_then(|x| x.as_u64()).map(|n| n as usize).unwrap_or(8),
                fresh: v.get("fresh").and_then(|x| x.as_bool()).unwrap_or(false),
                location: v.get("location").and_then(|x| x.as_str()),
                language: v.get("language").and_then(|x| x.as_str()),
                page: v.get("page").and_then(|x| x.as_u64()).map(|n| n as usize),
            };
            match tk.search.search_full(q, opts).await { Ok(r) => r.format_compact(), Err(e) => format!("web_search error: {e}") }
        }
        "web_fetch" => {
            let opts = FetchOptions {
                format: TinyFetchFormat::parse(v.get("format").and_then(|x| x.as_str())),
                render: v.get("render").and_then(|x| x.as_bool()).unwrap_or(false),
            };
            let batch_urls: Vec<String> = v.get("urls").and_then(|x| x.as_array())
                .map(|a| a.iter().filter_map(|u| u.as_str().map(str::to_string)).take(10).collect())
                .unwrap_or_default();
            if !batch_urls.is_empty() {
                let res = tk.fetch.fetch_batch(&batch_urls, opts).await;
                res.into_iter().enumerate().map(|(i, r)| match r {
                    Ok(p) => p.format_compact(),
                    Err(e) => format!("URL[{}] ({}) error: {e}", i + 1, batch_urls.get(i).map(String::as_str).unwrap_or("")),
                }).collect::<Vec<_>>().join("\n\n---\n\n")
            } else {
                let url = v.get("url").and_then(|x| x.as_str()).unwrap_or("");
                match tk.fetch.fetch_with_options(url, opts).await { Ok(p) => p.format_compact(), Err(e) => format!("web_fetch error: {e}") }
            }
        }
        other => format!("Unknown tool '{other}'"),
    }
}

fn spill_history_to_disk(dir: &PathBuf, rid: &str, items: &[ResponseItem]) -> Result<()> {
    fs::create_dir_all(dir)?;
    let mut f = OpenOptions::new().create(true).truncate(true).write(true).open(dir.join(format!("{rid}.jsonl")))?;
    for item in items { writeln!(f, "{}", serde_json::to_string(item)?)?; }
    Ok(())
}

pub fn worker_web_tools() -> Vec<ToolDefinition> {
    vec![
        ToolDefinition::function("web_search", "Search the web. Supports category, location, language, pagination, and live freshness.", json!({
            "type": "object", "properties": {
                "query": { "type": "string", "description": "Search query." },
                "category": { "type": "string", "enum": ALL_SEARCH_CATEGORIES, "description": "general, it, science, news, research paper, company, people, personal site, financial report, images/videos/music/files/maps." },
                "fresh": { "type": "boolean", "description": "Default false. Set true ONLY for live/breaking/just-released info or after a stale miss." },
                "location": { "type": "string", "description": "Optional country/region hint (e.g. 'US', 'GB', 'JP')." },
                "language": { "type": "string", "description": "Optional language code (e.g. 'en', 'de', 'ja')." },
                "page": { "type": "integer", "minimum": 0, "maximum": 10, "description": "Optional pagination offset (0-10)." },
                "limit": { "type": "integer", "minimum": 1, "maximum": 10, "description": "Max results (default 8)." }
            }, "required": ["query"], "additionalProperties": false
        })),
        ToolDefinition::function("web_fetch", "Fetch 1 URL (`url`) or up to 10 URLs (`urls`) in parallel. Uses fast direct fetch first and auto-escalates JavaScript-rendered pages; set `render=true` or `format=\"json\"|\"html\"` when needed.", json!({
            "type": "object", "properties": {
                "url": { "type": "string", "description": "Single URL to fetch." },
                "urls": { "type": "array", "items": { "type": "string" }, "maxItems": 10, "description": "Up to 10 URLs to fetch in parallel." },
                "format": { "type": "string", "enum": ["markdown", "html", "json"], "description": "Output format (default 'markdown'; 'json' returns structured page data)." },
                "render": { "type": "boolean", "description": "Force browser rendering (default false: fast fetch first with automatic escalation)." }
            }, "additionalProperties": false
        })),
    ]
}

/// Handles `web_research_spawn` / `web_research_send` / `web_research_kill`.
/// Returns `Some((dispatched_ok, output))` where `dispatched_ok` is `true` only when a spawn or
/// follow-up actually started work (so invalid/duplicate/polling errors never trigger auto-sleep).
pub fn handle_web_research_call(mgr: &mut WebResearchManager, name: &str, args: &str) -> Option<(bool, String)> {
    if !matches!(name, "web_research_spawn" | "web_research_send" | "web_research_kill") { return None; }
    let Ok(v) = extract_json_value(args) else { return Some((false, format!("Invalid JSON args for {name}"))); };
    Some(match name {
        "web_research_spawn" => match mgr.spawn(v.get("plan").and_then(|x| x.as_str()).unwrap_or(""), v.get("report_format").and_then(|x| x.as_str()).unwrap_or("Concise factual bullets with source URLs.")) {
            Ok(id) => (true, format!("ok ({id})")),
            Err(e) => (false, format!("web_research_spawn error: {e}")),
        },
        "web_research_send" => match mgr.send(v.get("research_id").and_then(|x| x.as_str()).unwrap_or(""), v.get("message").and_then(|x| x.as_str()).unwrap_or("")) {
            Ok(out) => (true, out),
            Err(e) => (false, format!("web_research_send error: {e}")),
        },
        _ => (false, mgr.kill(v.get("research_id").and_then(|x| x.as_str()).unwrap_or(""))),
    })
}

pub fn parent_web_research_tools() -> Vec<ToolDefinition> {
    vec![
        ToolDefinition::function("web_research_spawn", "Start an async background web-research worker for live external web or documentation lookups (never for local files or debugging workspace code). This worker starts fresh and sees ONLY what you pass in `plan` and `report_format`. Split broad topics into parallel calls; when you have no local work left, end your turn with NO tool calls to sleep until reports arrive automatically.", json!({
            "type": "object", "properties": {
                "plan": { "type": "string", "description": "Self-contained search/fetch plan. Include all needed context, versions, and every active rule or ban (such as forbidden sources or anti-cheat rules) because this worker has no access to your history. Note if live freshness (`fresh=true`) or a specific source category is needed." },
                "report_format": { "type": "string", "description": "Exact facts needed and desired report format." }
            },
            "required": ["plan", "report_format"], "additionalProperties": false
        })),
        ToolDefinition::function("web_research_send", "Send a specific NEW follow-up question to an already-completed web research thread when you need additional facts beyond its delivered report. Never call this to check status or poll a running worker.", json!({
            "type": "object", "properties": {
                "research_id": { "type": "string", "description": "Research worker ID returned by `web_research_spawn` (e.g. `wr-1`)." },
                "message": { "type": "string", "description": "Self-contained follow-up question or extra facts needed from this research thread, including any new rules or constraints." }
            }, "required": ["research_id", "message"], "additionalProperties": false
        })),
        ToolDefinition::function("web_research_kill", "Cancel a running web research worker and free its memory.", json!({
            "type": "object", "properties": {
                "research_id": { "type": "string", "description": "Research worker ID to cancel (e.g. `wr-1`)." }
            }, "required": ["research_id"], "additionalProperties": false
        })),
    ]
}
