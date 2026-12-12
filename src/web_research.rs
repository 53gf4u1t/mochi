use crate::{
    exa::ALL_SEARCH_CATEGORIES, llm::{LlmClient, ResponseItem, ResponseRequest, ToolChoice},
    openai_types::ToolDefinition, prompts::extract_json_value, web_fetch::WebFetcher,
    web_search::RustXngClient,
};
use anyhow::{Result, anyhow};
use serde_json::json;
use std::{collections::{HashMap, VecDeque}, fs::{self, OpenOptions}, io::Write, path::PathBuf, sync::{Arc, atomic::{AtomicUsize, Ordering}}};
use tokio::{sync::{Mutex, Semaphore, mpsc}, task::JoinHandle};

const MAX_CONCURRENT_WORKERS: usize = 6;
const MAX_WORKER_STEPS: usize = 6;
const MAX_THREADS_IN_RAM: usize = 16;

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
        let id = format!("wr-{}", self.next_id.fetch_add(1, Ordering::Relaxed));
        let prompt = format!("SEARCH PLAN:\n{plan}\n\nREQUIRED REPORT FORMAT & PURPOSE:\n{report_format}");
        let history = Arc::new(Mutex::new(vec![ResponseItem::user(prompt)]));
        let running = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let handle = self.launch_worker(id.clone(), Arc::clone(&history), Arc::clone(&running));
        self.slots.insert(id.clone(), WorkerSlot { handle: Some(handle), history, running });
        self.touch_lru(&id);
        Ok(id)
    }

    pub fn send(&mut self, research_id: &str, message: &str) -> Result<String> {
        let slot = self.slots.get_mut(research_id).ok_or_else(|| anyhow!("unknown research_id '{research_id}'"))?;
        if slot.running.load(Ordering::Relaxed) {
            return Err(anyhow!("research '{research_id}' is still running; wait for its report or kill it first"));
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
        if self.active_count() == 0 {
            let drained = self.drain_completed();
            return drained.into_iter().next();
        }
        self.rx.recv().await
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
    let instructions = "You are a lightweight web extraction worker. Follow the SEARCH PLAN and output ONLY facts, quotes, numbers, and source URLs directly observed in fetched results matching REQUIRED REPORT FORMAT. Do NOT speculate or add training memory.\n\
Search decision rules (balance free local engines with Exa):\n\
1. Start FREE when it fits: use `category=\"it\"` for repos/packages/crates/npm/HN (`github`, `crates.io`, `npm`, `hackernews`, $0) or `category=\"science\"` for known arXiv preprints ($0) with `fresh=false`.\n\
2. Use Exa `lite` (`fresh=false`) whenever semantic web/entity quality helps: `category=\"general\"` (official docs, tutorials, error troubleshooting, comparisons), `research paper` (concept-based paper discovery), `company` (vendor/product pages), `personal site` (engineering blogs/postmortems), `financial report`, `people`, or `news`.\n\
3. Upgrade to `fresh=true` (Exa `auto` live crawl) ONLY when live/today/just-released info matters OR an earlier `fresh=false` search returned stale/missing results for an exact symbol or error.\n\
4. Once snippets point to an authoritative doc/page URL, call `web_fetch(url)` (free) instead of running more searches. If absent from fetched pages, state 'Not found in fetched sources.'";
    for _ in 0..MAX_WORKER_STEPS {
        let snap = history.lock().await.clone();
        let resp = llm.respond(
            ResponseRequest::new(model, &snap).with_instructions(instructions).with_tools(&tools, ToolChoice::Auto).with_session_id(session_id),
        ).await?;
        history.lock().await.extend(resp.output.clone());
        let calls: Vec<(String, String, String)> = resp.function_calls().into_iter().map(|(c, n, a)| (c.to_string(), n.to_string(), a.to_string())).collect();
        if calls.is_empty() {
            let txt = resp.output_text().trim().to_string();
            return Ok(if txt.is_empty() { "No facts extracted.".into() } else { txt });
        }
        for (cid, name, args) in calls {
            let out = run_worker_tool(tk, &name, &args).await;
            history.lock().await.push(ResponseItem::function_call_output(cid, out));
        }
    }
    let mut snap = history.lock().await.clone();
    snap.push(ResponseItem::user("Step budget reached. Synthesize ONLY the facts & source URLs already fetched above."));
    let final_resp = llm.respond(ResponseRequest::new(model, &snap).with_instructions(instructions).with_tools(&tools, ToolChoice::None).with_session_id(session_id)).await?;
    Ok(final_resp.output_text().trim().to_string())
}

async fn run_worker_tool(tk: &WebToolkit, name: &str, args: &str) -> String {
    let Ok(v) = extract_json_value(args) else { return format!("Invalid JSON args for {name}"); };
    match name {
        "web_search" => {
            let q = v.get("query").and_then(|x| x.as_str()).unwrap_or("");
            let cat = v.get("category").and_then(|x| x.as_str());
            let fresh = v.get("fresh").and_then(|x| x.as_bool()).unwrap_or(false);
            match tk.search.search_with_options(q, cat, 8, fresh).await { Ok(r) => r.format_compact(), Err(e) => format!("web_search error: {e}") }
        }
        "web_fetch" => {
            let url = v.get("url").and_then(|x| x.as_str()).unwrap_or("");
            match tk.fetch.fetch(url).await { Ok(p) => p.format_compact(), Err(e) => format!("web_fetch error: {e}") }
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
        ToolDefinition::function("web_search", "Balanced web search (<=8 results with highlights). Prefer free `it` (repos/packages/HN) or `science` (arXiv) when they fit; use Exa `lite` (`general` for docs/web, or `research paper`/`company`/`personal site`/`news`/`financial report`/`people`) when semantic/doc quality helps; set `fresh=true` (Exa `auto` live crawl) for live/just-released data or after a stale miss.", json!({
            "type": "object", "properties": {
                "query": { "type": "string" },
                "category": { "type": "string", "enum": ALL_SEARCH_CATEGORIES, "description": "Free: it (repos/packages/HN), science (arXiv), images/videos/music/files/maps. Exa lite: general (docs/guides/web), research paper, company, personal site, news, financial report, people." },
                "fresh": { "type": "boolean", "description": "Default false. Set true ONLY for live/breaking/just-released info or after a stale miss." }
            }, "required": ["query"], "additionalProperties": false
        })),
        ToolDefinition::function("web_fetch", "Fetch a URL locally, strip boilerplate with Readability, and return clean Markdown capped at ~10,000 chars.", json!({
            "type": "object", "properties": { "url": { "type": "string" } }, "required": ["url"], "additionalProperties": false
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
        ToolDefinition::function("web_research_send", "Send a follow-up instruction to an existing web research thread.", json!({
            "type": "object", "properties": { "research_id": { "type": "string" }, "message": { "type": "string" } }, "required": ["research_id", "message"], "additionalProperties": false
        })),
        ToolDefinition::function("web_research_kill", "Cancel a running web research worker and immediately free its memory.", json!({
            "type": "object", "properties": { "research_id": { "type": "string" } }, "required": ["research_id"], "additionalProperties": false
        })),
    ]
}
