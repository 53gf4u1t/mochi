use crate::{
    exa::ALL_SEARCH_CATEGORIES, llm::{LlmClient, ResponseItem, ResponseRequest, ToolChoice},
    openai_types::ToolDefinition, prompts::{REACTIVE_PARALLEL_TOOL_RULE, extract_json_value},
    tinyfish::TinyFetchFormat,
    web_fetch::{FetchOptions, WebFetcher},
    web_search::{RustXngClient, SearchOptions},
};
use anyhow::{Result, anyhow};
use serde_json::json;
use std::{collections::{HashMap, HashSet, VecDeque}, fs::{self, OpenOptions}, io::Write, path::PathBuf, sync::{Arc, atomic::{AtomicUsize, Ordering}}, time::Duration};
use tokio::{sync::{Mutex, Semaphore, mpsc}, task::JoinHandle};

const MAX_CONCURRENT_WORKERS: usize = 6;
const MAX_WORKER_STEPS: usize = 6;
const MAX_THREADS_IN_RAM: usize = 16;
pub const WEB_WAIT_TIMEOUT_SECS: u64 = 45;

pub fn is_web_research_tool(name: &str) -> bool {
    matches!(name, "web_research_spawn" | "web_research_send" | "web_research_kill")
}

/// Puts the calling agent to sleep until the next in-flight background web research completes
/// (bounded by `WEB_WAIT_TIMEOUT_SECS`), waking immediately on first result.
pub async fn sleep_until_next_result(mgr: &mut WebResearchManager) -> Option<ResearchNotification> {
    if mgr.active_count() == 0 {
        return mgr.drain_completed().into_iter().next();
    }
    tokio::time::timeout(Duration::from_secs(WEB_WAIT_TIMEOUT_SECS), mgr.wait_for_next())
        .await
        .ok()
        .flatten()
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
    plan_key: String,
    sent_keys: HashSet<String>,
}

fn normalize_plan_key(plan: &str) -> String {
    plan.split_whitespace().collect::<Vec<_>>().join(" ").to_ascii_lowercase()
}

/// Parent-owned async manager for spawning, messaging, killing, and auto-receiving cheap WebResearchAgent tasks.
pub struct WebResearchManager {
    llm: Arc<dyn LlmClient>, model: String, toolkit: WebToolkit, spill_dir: Option<PathBuf>, session_prefix: String,
    sem: Arc<Semaphore>, next_id: AtomicUsize, slots: HashMap<String, WorkerSlot>,
    lru_order: VecDeque<String>, tx: mpsc::UnboundedSender<ResearchNotification>, rx: mpsc::UnboundedReceiver<ResearchNotification>,
}

impl WebResearchManager {
    pub fn new(llm: Arc<dyn LlmClient>, model: String, toolkit: WebToolkit, spill_dir: Option<PathBuf>) -> Self {
        let (tx, rx) = mpsc::unbounded_channel();
        Self { llm, model, toolkit, spill_dir, session_prefix: "mochi:global:default:web_research:worker".into(), sem: Arc::new(Semaphore::new(MAX_CONCURRENT_WORKERS)), next_id: AtomicUsize::new(1), slots: HashMap::new(), lru_order: VecDeque::new(), tx, rx }
    }
    pub fn with_session_prefix(mut self, prefix: impl Into<String>) -> Self { self.session_prefix = prefix.into(); self }
    pub fn active_count(&self) -> usize { self.slots.values().filter(|s| s.running.load(Ordering::Relaxed)).count() }

    pub fn spawn(&mut self, plan: &str, report_format: &str) -> Result<String> {
        let plan_key = normalize_plan_key(plan);
        if !plan_key.is_empty()
            && let Some((existing_id, _)) = self
                .slots
                .iter()
                .find(|(_, s)| s.running.load(Ordering::Relaxed) && s.plan_key == plan_key)
        {
            return Err(anyhow!(
                "web research '{existing_id}' is already running for this plan — do not re-spawn; continue other work or wait for its report"
            ));
        }
        let id = format!("wr-{}", self.next_id.fetch_add(1, Ordering::Relaxed));
        let prompt = format!("SEARCH PLAN:\n{plan}\n\nREQUIRED REPORT FORMAT & PURPOSE:\n{report_format}");
        let history = Arc::new(Mutex::new(vec![ResponseItem::user(prompt)]));
        let running = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let handle = self.launch_worker(id.clone(), Arc::clone(&history), Arc::clone(&running));
        let mut sent_keys = HashSet::new();
        if !plan_key.is_empty() { sent_keys.insert(plan_key.clone()); }
        self.slots.insert(id.clone(), WorkerSlot { handle: Some(handle), history, running, plan_key, sent_keys });
        self.touch_lru(&id);
        Ok(id)
    }

    pub fn send(&mut self, research_id: &str, message: &str) -> Result<String> {
        let slot = self.slots.get_mut(research_id).ok_or_else(|| anyhow!("unknown research_id '{research_id}'"))?;
        if slot.running.load(Ordering::Relaxed) {
            return Err(anyhow!("research '{research_id}' is still running; wait for its report or kill it first"));
        }
        let msg_key = normalize_plan_key(message);
        if msg_key.is_empty() || !slot.sent_keys.insert(msg_key) {
            return Err(anyhow!(
                "duplicate or empty follow-up to '{research_id}' rejected — you already asked this (check the `[WebResearch {research_id} done]` report in your transcript). NEVER call `web_research_send` to poll or repeat an existing query."
            ));
        }
        let ctx = WorkerCtx {
            rid: research_id.to_string(), session_id: format!("{}-{research_id}", self.session_prefix), llm: Arc::clone(&self.llm), model: self.model.clone(),
            tk: self.toolkit.clone(), sem: Arc::clone(&self.sem), history: Arc::clone(&slot.history),
            running: Arc::clone(&slot.running), tx: self.tx.clone(), spill_dir: self.spill_dir.clone(),
        };
        ctx.running.store(true, Ordering::Relaxed);
        let msg = message.to_string();
        slot.handle = Some(tokio::spawn(async move {
            ctx.history.lock().await.push(ResponseItem::user(msg));
            run_worker_task(ctx).await;
        }));
        self.touch_lru(research_id);
        Ok(format!("Continued research thread '{research_id}' in background."))
    }

    pub fn kill(&mut self, research_id: &str) -> String {
        if let Some(mut slot) = self.slots.remove(research_id) {
            if let Some(h) = slot.handle.take() { h.abort(); }
            slot.running.store(false, Ordering::Relaxed);
            self.lru_order.retain(|x| x != research_id);
            format!("Killed research '{research_id}' and freed its memory.")
        } else { format!("Research '{research_id}' not found (already finished or killed).") }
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
        let ctx = WorkerCtx { rid, session_id, llm: Arc::clone(&self.llm), model: self.model.clone(), tk: self.toolkit.clone(), sem: Arc::clone(&self.sem), history, running, tx: self.tx.clone(), spill_dir: self.spill_dir.clone() };
        tokio::spawn(async move { run_worker_task(ctx).await; })
    }
}

impl Drop for WebResearchManager { fn drop(&mut self) { self.kill_all(); } }

struct WorkerCtx {
    rid: String, session_id: String, llm: Arc<dyn LlmClient>, model: String, tk: WebToolkit, sem: Arc<Semaphore>,
    history: Arc<Mutex<Vec<ResponseItem>>>, running: Arc<std::sync::atomic::AtomicBool>,
    tx: mpsc::UnboundedSender<ResearchNotification>, spill_dir: Option<PathBuf>,
}

async fn run_worker_task(ctx: WorkerCtx) {
    let _permit = match ctx.sem.acquire_owned().await { Ok(p) => p, Err(_) => return };
    let res = execute_worker_loop(&ctx.llm, &ctx.model, &ctx.session_id, &ctx.tk, &ctx.history).await;
    if let Some(dir) = &ctx.spill_dir { let _ = spill_history_to_disk(dir, &ctx.rid, &ctx.history.lock().await); }
    ctx.running.store(false, Ordering::Relaxed);
    let notif = match res {
        Ok(report) => ResearchNotification { research_id: ctx.rid, ok: true, report },
        Err(e) => ResearchNotification { research_id: ctx.rid, ok: false, report: format!("Research error: {e}") },
    };
    let _ = ctx.tx.send(notif);
}

async fn execute_worker_loop(llm: &Arc<dyn LlmClient>, model: &str, session_id: &str, tk: &WebToolkit, history: &Arc<Mutex<Vec<ResponseItem>>>) -> Result<String> {
    let tools = worker_web_tools();
    let instructions = format!(
        "You are a lightweight web extraction worker. Follow the SEARCH PLAN and output ONLY facts, quotes, numbers, and source URLs directly observed in fetched results matching REQUIRED REPORT FORMAT. Do NOT speculate or add training memory.\n\
Search & Fetch decision rules:\n\
1. Use `web_search` with optional `category`, `location` (e.g. `US`), `language` (e.g. `en`), `page` (`0..=10`), and `fresh=true` (ONLY for live/breaking/just-released info or after a stale miss).\n\
2. Once snippets point to authoritative doc/page URLs, use `web_fetch` instead of running more searches. You can pass a single `url` OR batch up to 10 `urls` in one call. Default `format=\"markdown\"` + `render=false` tries fast local fetch first and auto-escalates JS SPAs / Cloudflare pages to cloud browser fetch; set `render=true` explicitly for known JS-heavy SPAs or `format=\"json\"`/`\"html\"` when structured DOM trees/tables are needed.\n\
3. If a fact is absent from fetched sources, state 'Not found in fetched sources.'\n\
{REACTIVE_PARALLEL_TOOL_RULE}"
    );
    for _ in 0..MAX_WORKER_STEPS {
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
        ToolDefinition::function("web_search", "Unified web search (TinyFish free SERP + knowledge graph / Exa semantic & fresh / optional local RustXNG). Supports category, location, language, pagination, and live freshness.", json!({
            "type": "object", "properties": {
                "query": { "type": "string" },
                "category": { "type": "string", "enum": ALL_SEARCH_CATEGORIES, "description": "general, it, science, news, research paper, company, people, personal site, financial report, images/videos/music/files/maps." },
                "fresh": { "type": "boolean", "description": "Default false. Set true ONLY for live/breaking/just-released info or after a stale miss." },
                "location": { "type": "string", "description": "Optional country/region hint (e.g. 'US', 'GB', 'JP')." },
                "language": { "type": "string", "description": "Optional language code (e.g. 'en', 'de', 'ja')." },
                "page": { "type": "integer", "minimum": 0, "maximum": 10, "description": "Optional pagination offset (0-10)." },
                "limit": { "type": "integer", "minimum": 1, "maximum": 10, "description": "Max results (default 8)." }
            }, "required": ["query"], "additionalProperties": false
        })),
        ToolDefinition::function("web_fetch", "Fetch 1 URL (`url`) or batch up to 10 URLs (`urls`) cleanly. Uses fast local Readability first with automatic TinyFish cloud-browser escalation for JS SPAs / Cloudflare pages, or direct cloud rendering via `render=true` / `format=\"json\"|\"html\"`.", json!({
            "type": "object", "properties": {
                "url": { "type": "string", "description": "Single URL to fetch." },
                "urls": { "type": "array", "items": { "type": "string" }, "maxItems": 10, "description": "Up to 10 URLs to fetch in parallel." },
                "format": { "type": "string", "enum": ["markdown", "html", "json"], "description": "Output format (default 'markdown'; 'json' returns structured DOM tree via TinyFish)." },
                "render": { "type": "boolean", "description": "Force cloud browser rendering via TinyFish (default false: fast local first + auto-escalation)." }
            }, "additionalProperties": false
        })),
    ]
}

pub fn handle_web_research_call(mgr: &mut WebResearchManager, name: &str, args: &str) -> Option<String> {
    if !matches!(name, "web_research_spawn" | "web_research_send" | "web_research_kill") { return None; }
    let Ok(v) = extract_json_value(args) else { return Some(format!("Invalid JSON args for {name}")); };
    Some(match name {
        "web_research_spawn" => match mgr.spawn(v.get("plan").and_then(|x| x.as_str()).unwrap_or(""), v.get("report_format").and_then(|x| x.as_str()).unwrap_or("Concise factual bullets with source URLs.")) {
            Ok(id) => format!("Spawned background web research '{id}' (report arrives automatically when done)."),
            Err(e) => format!("web_research_spawn error: {e}"),
        },
        "web_research_send" => mgr.send(v.get("research_id").and_then(|x| x.as_str()).unwrap_or(""), v.get("message").and_then(|x| x.as_str()).unwrap_or("")).unwrap_or_else(|e| format!("web_research_send error: {e}")),
        _ => mgr.kill(v.get("research_id").and_then(|x| x.as_str()).unwrap_or("")),
    })
}

pub fn parent_web_research_tools() -> Vec<ToolDefinition> {
    vec![
        ToolDefinition::function("web_research_spawn", "Spawn a cheap, fast background INTERNET web-research worker (non-reasoning extraction model) for live external web/docs lookups ONLY—never for reading local workspace files (use bash/local tools). Split broad research into small focused parallel calls; output arrives automatically.", json!({
            "type": "object", "properties": { "plan": { "type": "string", "description": "Exact search/fetch plan (single query or branching steps). Explicitly state if live freshness (`fresh=true`: breaking news, live pricing, brand-new issues) or a specific source type (repos/packages, papers, companies, news) is required." }, "report_format": { "type": "string", "description": "Exact facts needed, purpose, and desired report format." } },
            "required": ["plan", "report_format"], "additionalProperties": false
        })),
        ToolDefinition::function("web_research_send", "Send a genuinely NEW follow-up question to a COMPLETED research thread ONLY if its report missed a specific fact. NEVER call this to poll, nudge, or repeat a query—reports arrive automatically.", json!({
            "type": "object", "properties": { "research_id": { "type": "string" }, "message": { "type": "string" } }, "required": ["research_id", "message"], "additionalProperties": false
        })),
        ToolDefinition::function("web_research_kill", "Cancel a running web research worker and immediately free its memory.", json!({
            "type": "object", "properties": { "research_id": { "type": "string" } }, "required": ["research_id"], "additionalProperties": false
        })),
    ]
}
