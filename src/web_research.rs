use crate::{
    agent_runtime::{RejectedCallBreaker, normalize_tool_calls},
    config::MochiConfig,
    exa::ALL_SEARCH_CATEGORIES,
    llm::{LlmClient, ResponseItem, ResponseRequest, ToolChoice},
    openai_types::ToolDefinition,
    prompts::{extract_json_value, web_research_system_prompt},
    system_log::{self, SystemEventKind},
    tinyfish::TinyFetchFormat,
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

pub fn is_web_research_tool(name: &str) -> bool { name == "web_research" }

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

struct WorkerSlot { handle: Option<JoinHandle<()>>, history: Arc<Mutex<Vec<ResponseItem>>>, running: Arc<AtomicBool> }

pub struct WebResearchManager {
    config: MochiConfig, llm: Arc<dyn LlmClient>, model: String, toolkit: WebToolkit, spill_dir: Option<PathBuf>,
    session_prefix: String, max_steps: usize, sem: Arc<Semaphore>, next_id: AtomicUsize,
    slots: HashMap<String, WorkerSlot>, lru_order: VecDeque<String>,
    tx: mpsc::UnboundedSender<ResearchNotification>, rx: mpsc::UnboundedReceiver<ResearchNotification>,
}

impl WebResearchManager {
    pub fn new(llm: Arc<dyn LlmClient>, model: String, toolkit: WebToolkit, spill_dir: Option<PathBuf>) -> Self {
        let (tx, rx) = mpsc::unbounded_channel();
        Self {
            config: MochiConfig::for_workspace("."), llm, model, toolkit, spill_dir,
            session_prefix: "mochi:global:default:web_research:worker".into(), max_steps: 0,
            sem: Arc::new(Semaphore::new(MAX_CONCURRENT_WORKERS)), next_id: AtomicUsize::new(1),
            slots: HashMap::new(), lru_order: VecDeque::new(), tx, rx,
        }
    }
    pub fn with_config(mut self, config: MochiConfig) -> Self { self.config = config; self }
    pub fn with_session_prefix(mut self, prefix: impl Into<String>) -> Self { self.session_prefix = prefix.into(); self }
    pub fn with_max_steps(mut self, max_steps: usize) -> Self { self.max_steps = max_steps; self }
    pub fn active_count(&self) -> usize { self.slots.values().filter(|s| s.running.load(Ordering::Relaxed)).count() }
    pub fn has_slot(&self, research_id: &str) -> bool { self.slots.contains_key(research_id) }

    fn build_worker_ctx(&self, rid: String, history: Arc<Mutex<Vec<ResponseItem>>>, running: Arc<AtomicBool>) -> WorkerCtx {
        WorkerCtx {
            config: self.config.clone(), session_id: format!("{}-{rid}", self.session_prefix), rid,
            llm: Arc::clone(&self.llm), model: self.model.clone(), tk: self.toolkit.clone(), max_steps: self.max_steps,
            sem: Arc::clone(&self.sem), history, running, tx: self.tx.clone(), spill_dir: self.spill_dir.clone(),
        }
    }

    pub fn spawn(&mut self, prompt: &str) -> Result<String> {
        let prompt = prompt.trim();
        if prompt.is_empty() { return Err(anyhow!("non-empty `prompt` is required")); }
        let id = format!("wr-{}", self.next_id.fetch_add(1, Ordering::Relaxed));
        let history = Arc::new(Mutex::new(vec![ResponseItem::user(prompt)]));
        let running = Arc::new(AtomicBool::new(true));
        let ctx = self.build_worker_ctx(id.clone(), Arc::clone(&history), Arc::clone(&running));
        let handle = tokio::spawn(async move { run_worker_task(ctx).await });
        self.slots.insert(id.clone(), WorkerSlot { handle: Some(handle), history, running });
        self.touch_lru(&id);
        Ok(id)
    }

    pub fn send(&mut self, research_id: &str, message: &str) -> Result<String> {
        let message = message.trim();
        if message.is_empty() { return Err(anyhow!("non-empty `message` is required")); }
        let (history, running) = {
            let slot = self.slots.get(research_id).ok_or_else(|| anyhow!("unknown research_id '{research_id}'"))?;
            if slot.running.load(Ordering::Relaxed) {
                return Err(anyhow!("research '{research_id}' is still running; wait for completion or call `web_research` action=kill"));
            }
            (Arc::clone(&slot.history), Arc::clone(&slot.running))
        };
        let ctx = self.build_worker_ctx(research_id.to_string(), history, running);
        ctx.running.store(true, Ordering::Relaxed);
        let msg_owned = message.to_string();
        let handle = tokio::spawn(async move {
            ctx.history.lock().await.push(ResponseItem::user(msg_owned));
            run_worker_task(ctx).await;
        });
        if let Some(slot) = self.slots.get_mut(research_id) { slot.handle = Some(handle); }
        self.touch_lru(research_id);
        Ok("ok".into())
    }

    pub fn kill(&mut self, research_id: &str) -> String {
        if let Some(mut slot) = self.slots.remove(research_id) {
            if let Some(h) = slot.handle.take() { h.abort(); }
            slot.running.store(false, Ordering::Relaxed);
            self.lru_order.retain(|x| x != research_id);
            "ok".into()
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
    max_steps: usize, sem: Arc<Semaphore>, history: Arc<Mutex<Vec<ResponseItem>>>,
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
    let instructions = web_research_system_prompt();
    let step_limit = crate::config::effective_step_limit(ctx.max_steps);
    let mut breaker = RejectedCallBreaker::default();
    let mut parse_errs = 0usize;
    for _ in 0..step_limit {
        let snap = ctx.history.lock().await.clone();
        let resp = ctx.llm.respond(ResponseRequest::new(&ctx.model, &snap).with_instructions(&instructions).with_tools(&tools, ToolChoice::Auto).with_session_id(&ctx.session_id)).await?;
        let (out_items, calls) = normalize_tool_calls(&resp);
        let truncated_calls = resp.incomplete_reason.is_some()
            && (calls.is_empty() || calls.iter().any(|(_, _, a)| a.contains("\"_truncated_invalid_json\"")));
        if truncated_calls {
            parse_errs += 1;
            if parse_errs > 5 { return Err(anyhow!("WebResearchAgent exceeded truncated response retry limit")); }
            ctx.history.lock().await.push(ResponseItem::user("Previous response was truncated. Call `web_search`/`web_fetch` or return your cited report."));
            continue;
        }
        ctx.history.lock().await.extend(out_items);
        if calls.is_empty() {
            let txt = resp.output_text().trim().to_string();
            if txt.is_empty() {
                parse_errs += 1;
                if parse_errs > 5 { return Err(anyhow!("WebResearchAgent exceeded empty response retry limit")); }
                ctx.history.lock().await.push(ResponseItem::user("Empty response. Call `web_search`/`web_fetch` or return your cited report."));
                continue;
            }
            return Ok(txt);
        }
        parse_errs = 0;
        let results = join_all(calls.into_iter().map(|(cid, name, args)| {
            let (tk_c, cfg_c) = (ctx.tk.clone(), ctx.config.clone());
            async move { (cid.clone(), name.clone(), args.clone(), run_worker_tool(&cfg_c, &tk_c, &cid, &name, &args).await) }
        })).await;
        let (mut h_guard, mut pending_redirect, mut abort_msg) = (ctx.history.lock().await, None::<String>, None::<String>);
        for (cid, name, args, (ok, out)) in results {
            if let Some(ref msg) = abort_msg {
                h_guard.push(ResponseItem::function_call_output(cid, format!("Skipped `{name}`: {msg}")));
                continue;
            }
            if ok { breaker.record_progress(); }
            else if let Some(msg) = breaker.track_rejection(&name, &args, &mut pending_redirect) { abort_msg = Some(msg); }
            h_guard.push(ResponseItem::function_call_output(cid, out));
        }
        if let Some(msg) = abort_msg { return Err(anyhow!("WebResearchAgent {msg}")); }
        if let Some(r) = pending_redirect { h_guard.push(ResponseItem::user(r)); }
    }
    let mut snap = ctx.history.lock().await.clone();
    snap.push(ResponseItem::user("Step limit reached. Synthesize only the verified facts and URLs already fetched."));
    let final_resp = ctx.llm.respond(ResponseRequest::new(&ctx.model, &snap).with_instructions(&instructions).with_tools(&tools, ToolChoice::None).with_session_id(&ctx.session_id)).await?;
    Ok(final_resp.output_text().trim().to_string())
}

async fn run_worker_tool(config: &MochiConfig, tk: &WebToolkit, call_id: &str, name: &str, args: &str) -> (bool, String) {
    let Ok(v) = extract_json_value(args) else { return (false, format!("Invalid JSON args for {name}")); };
    if !v.is_object() || v.get("_truncated_invalid_json").and_then(Value::as_bool) == Some(true) {
        return (false, format!("Invalid JSON args for {name}"));
    }
    let t0 = Instant::now();
    match name {
        "web_search" => {
            let q = v.get("query").and_then(Value::as_str).unwrap_or("").trim();
            if q.is_empty() { return (false, "web_search error: non-empty `query` is required".into()); }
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
            (ok, out)
        }
        "web_fetch" => {
            let urls: Vec<String> = v.get("urls").and_then(Value::as_array)
                .map(|a| a.iter().filter_map(|u| u.as_str().map(str::to_string)).collect()).unwrap_or_default();
            if urls.is_empty() || urls.len() > 10 { return (false, "web_fetch error: provide 1..=10 `urls`".into()); }
            let opts = FetchOptions {
                format: TinyFetchFormat::parse(v.get("format").and_then(Value::as_str)),
                render: v.get("render").and_then(Value::as_bool).unwrap_or(false),
            };
            let (ok, out) = if urls.len() > 1 {
                let results = tk.fetch.fetch_batch(&urls, opts).await;
                let mut any_ok = false;
                let parts: Vec<String> = results.into_iter().enumerate().map(|(i, r)| match r {
                    Ok(p) => { any_ok = true; p.format_compact() }
                    Err(e) => format!("URL[{}] ({}) error: {e}", i + 1, urls.get(i).map(String::as_str).unwrap_or("")),
                }).collect();
                (any_ok, parts.join("\n\n---\n\n"))
            } else {
                match tk.fetch.fetch_with_options(&urls[0], opts).await {
                    Ok(p) => (true, p.format_compact()),
                    Err(e) => (false, format!("web_fetch error: {e}")),
                }
            };
            emit_web_exec(config, "web_fetch", call_id, ok, t0.elapsed().as_millis() as u64, out.len());
            (ok, out)
        }
        other => (false, format!("Unknown tool '{other}'")),
    }
}

fn emit_web_exec(config: &MochiConfig, tool: &str, call_id: &str, ok: bool, duration_ms: u64, out_chars: usize) {
    system_log::emit(config.project_id.as_deref(), config.conversation_id.as_deref(), SystemEventKind::ToolExec {
        agent: "web_research".into(), tool: tool.into(), call_id: call_id.into(), ok, duration_ms, out_chars,
    });
}

fn spill_history_to_disk(dir: &Path, rid: &str, items: &[ResponseItem]) -> Result<()> {
    fs::create_dir_all(dir)?;
    let mut f = OpenOptions::new().create(true).truncate(true).write(true).open(dir.join(format!("{rid}.jsonl")))?;
    for item in items { writeln!(f, "{}", serde_json::to_string(item)?)?; }
    Ok(())
}

pub fn worker_web_tools() -> Vec<ToolDefinition> {
    let cat_enum: Vec<Value> = ALL_SEARCH_CATEGORIES.iter().map(|c| json!(c)).collect();
    vec![
        ToolDefinition::function("web_search", "Search public web (location: US; language: en; page 0-10; limit 1-10).", json!({
            "type": "object",
            "properties": {
                "query": {"type": "string"}, "category": {"type": "string", "enum": cat_enum},
                "fresh": {"type": "boolean"}, "location": {"type": "string"}, "language": {"type": "string"},
                "page": {"type": "integer"}, "limit": {"type": "integer"}
            },
            "required": ["query"]
        })),
        ToolDefinition::function("web_fetch", "Fetch 1..=10 URLs.", json!({
            "type": "object",
            "properties": {
                "urls": {"type": "array", "items": {"type": "string"}},
                "format": {"type": "string", "enum": ["markdown", "html", "json"]},
                "render": {"type": "boolean"}
            },
            "required": ["urls"]
        })),
    ]
}

pub struct WebResearchCallOutcome { pub dispatched: bool, pub ok: bool, pub output: String }

pub fn handle_web_research_call(mgr: &mut WebResearchManager, name: &str, args: &str) -> Option<WebResearchCallOutcome> {
    if !is_web_research_tool(name) { return None; }
    let Ok(v) = extract_json_value(args) else {
        return Some(WebResearchCallOutcome { dispatched: false, ok: false, output: format!("Invalid JSON args for {name}") });
    };
    if !v.is_object() || v.get("_truncated_invalid_json").and_then(Value::as_bool) == Some(true) {
        return Some(WebResearchCallOutcome { dispatched: false, ok: false, output: format!("Invalid JSON args for {name}") });
    }
    let action = v.get("action").and_then(Value::as_str).unwrap_or("").trim();
    Some(match action {
        "spawn" => {
            let prompt = v.get("prompt").and_then(Value::as_str).unwrap_or("");
            match mgr.spawn(prompt) {
                Ok(id) => WebResearchCallOutcome { dispatched: true, ok: true, output: id },
                Err(e) => WebResearchCallOutcome { dispatched: false, ok: false, output: format!("web_research spawn error: {e}") },
            }
        }
        "send" => {
            let rid = v.get("research_id").and_then(Value::as_str).unwrap_or("").trim();
            let msg = v.get("message").and_then(Value::as_str).unwrap_or("");
            match mgr.send(rid, msg) {
                Ok(out) => WebResearchCallOutcome { dispatched: true, ok: true, output: out },
                Err(e) => WebResearchCallOutcome { dispatched: false, ok: false, output: format!("web_research send error: {e}") },
            }
        }
        "kill" => {
            let rid = v.get("research_id").and_then(Value::as_str).unwrap_or("").trim();
            let out = mgr.kill(rid);
            WebResearchCallOutcome { dispatched: false, ok: out == "ok", output: out }
        }
        other => WebResearchCallOutcome { dispatched: false, ok: false, output: format!("web_research error: unknown action '{other}'; use spawn|send|kill") },
    })
}

pub fn parent_web_research_tools() -> Vec<ToolDefinition> {
    vec![ToolDefinition::function(
        "web_research",
        "Async web worker: spawn(self-contained prompt)|send(research_id,message)|kill(research_id).",
        json!({
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["spawn", "send", "kill"]},
                "prompt": {"type": "string"}, "research_id": {"type": "string"}, "message": {"type": "string"}
            },
            "required": ["action"]
        }),
    )]
}
