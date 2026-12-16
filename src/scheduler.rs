use crate::{
    fs_util::atomic_write_private,
    openai_types::ToolDefinition,
    prompts::extract_json_value,
};
use anyhow::{Context, Result, anyhow, bail};
use jiff::{Timestamp, tz::Offset};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    collections::HashMap,
    fs::{self, OpenOptions},
    path::PathBuf,
    str::FromStr,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};
use tokio::{sync::mpsc, task::JoinHandle};

const MAX_PROMPT_CHARS: usize = 4000;
const MAX_DURATION_SECS: u64 = 31_536_000; // 1 year
const MAX_JITTER_MS: u64 = 30_000;
const MAX_ACTIVE_SCHEDULES: usize = 32;

pub fn is_schedule_tool(name: &str) -> bool {
    name == "schedule"
}

/// Unified native `schedule` tool definition shared across Companion, Executor, and ProjectFactAgent.
/// Only Companion (`allow_daemon = true`) may create persistent `is_daemon` standing schedules.
pub fn schedule_tool_def(allow_daemon: bool) -> ToolDefinition {
    let daemon_note = if allow_daemon {
        " Set `is_daemon: true` only for standing recurring jobs that should persist across task completion and restarts."
    } else {
        " Schedules are scoped to this run and auto-cancel when the task ends."
    };
    let mut props = json!({
        "action": {
            "type": "string",
            "enum": ["set", "list", "cancel"],
            "description": "'set' creates a timer/wake/cron, 'list' shows active schedules, 'cancel' stops one by schedule_id."
        },
        "duration_sec": {
            "type": ["integer", "null"],
            "minimum": 1,
            "maximum": 31536000,
            "description": "One-shot delay in seconds (mutually exclusive with wake_at and cron)."
        },
        "wake_at": {
            "type": ["string", "null"],
            "description": "One-shot RFC3339 timestamp in the future, e.g. '2026-12-15T14:30:00Z' (mutually exclusive with duration_sec and cron)."
        },
        "cron": {
            "type": ["string", "null"],
            "description": "Standard 5-field UTC cron expression ('min hour dom month dow', e.g. '*/5 * * * *'; mutually exclusive with duration_sec and wake_at)."
        },
        "prompt": {
            "type": ["string", "null"],
            "description": "Self-contained wakeup prompt delivered when this schedule fires (required for action='set')."
        },
        "timer_condition": {
            "type": ["string", "null"],
            "description": "One-shot only: cancels early if a matching event arrives ('never' default, 'any', or sender ID such as 'web_research', 'probe_hub', 'user')."
        },
        "max_iterations": {
            "type": ["integer", "null"],
            "minimum": 1,
            "description": "Cron only: maximum firings before stopping (null = unlimited until cancelled)."
        },
        "exact_timing": {
            "type": ["boolean", "null"],
            "description": "Cron only: true fires at exact wall-clock boundary; false (default) adds small jitter to avoid load spikes."
        },
        "schedule_id": {
            "type": ["string", "null"],
            "description": "Schedule ID to cancel (required for action='cancel')."
        },
        "reason": {
            "type": ["string", "null"],
            "description": "Why this timer, wake, or cron is needed (required for action='set')."
        }
    });
    if allow_daemon && let Some(obj) = props.as_object_mut() {
        obj.insert(
            "is_daemon".into(),
            json!({
                "type": ["boolean", "null"],
                "description": "Cron/wake_at only: true persists as a standing background job across task end and restarts (default false)."
            }),
        );
    }
    let mut required = vec![
        "action",
        "duration_sec",
        "wake_at",
        "cron",
        "prompt",
        "timer_condition",
        "max_iterations",
        "exact_timing",
        "schedule_id",
        "reason",
    ];
    if allow_daemon {
        required.push("is_daemon");
    }
    ToolDefinition::function(
        "schedule",
        format!(
            "Schedule an async one-shot timer (`duration_sec`), wall-clock wake (`wake_at`), or recurring 5-field UTC `cron` that wakes you with `prompt`, or `list`/`cancel` active schedules. Never use `bash` `sleep` as a timer.{daemon_note}"
        ),
        json!({
            "type": "object",
            "properties": props,
            "required": required,
            "additionalProperties": false
        }),
    )
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ScheduleTrigger {
    Duration {
        duration_sec: u64,
        fire_at_ms: i64,
    },
    WakeAt {
        wake_at: String,
        fire_at_ms: i64,
    },
    Cron {
        expression: String,
        #[serde(default)]
        exact_timing: bool,
        #[serde(default)]
        max_iterations: Option<usize>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScheduleEntry {
    pub id: String,
    pub owner_role: String,
    #[serde(default)]
    pub conversation_id: Option<String>,
    #[serde(default)]
    pub workspace_dir: Option<String>,
    pub trigger: ScheduleTrigger,
    pub prompt: String,
    #[serde(default = "default_timer_condition")]
    pub timer_condition: String,
    #[serde(default)]
    pub is_daemon: bool,
    pub created_at_ms: i64,
    pub next_fire_ms: i64,
    #[serde(default)]
    pub iterations_fired: usize,
}

fn default_timer_condition() -> String {
    "never".into()
}

#[derive(Debug, Clone)]
pub struct ScheduleNotification {
    pub schedule_id: String,
    pub prompt: String,
    pub iteration: usize,
    pub is_daemon: bool,
    pub remaining: Option<usize>,
}

impl ScheduleNotification {
    pub fn format_message(&self) -> String {
        let iter_tag = match self.remaining {
            Some(rem) => format!(" (iteration {}, {rem} remaining)", self.iteration),
            None if self.iteration > 1 => format!(" (iteration {})", self.iteration),
            None => String::new(),
        };
        format!("[Schedule {} fired{}]:\n{}", self.schedule_id, iter_tag, self.prompt)
    }
}

/// Standard 5-field UTC cron expression (`minute hour dom month dow`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CronExpr {
    minutes: Vec<u8>,
    hours: Vec<u8>,
    doms: Vec<u8>,
    months: Vec<u8>,
    dows: Vec<u8>, // 0 = Sunday .. 6 = Saturday
    dom_any: bool,
    dow_any: bool,
}

impl CronExpr {
    pub fn parse(raw: &str) -> Result<Self> {
        let parts: Vec<&str> = raw.split_whitespace().collect();
        if parts.len() != 5 {
            bail!("cron expression must have exactly 5 fields ('min hour dom month dow'), got {}", parts.len());
        }
        let minutes = parse_cron_field(parts[0], 0, 59, false)?;
        let hours = parse_cron_field(parts[1], 0, 23, false)?;
        let dom_any = parts[2] == "*";
        let doms = parse_cron_field(parts[2], 1, 31, false)?;
        let months = parse_cron_field(parts[3], 1, 12, false)?;
        let dow_any = parts[4] == "*";
        let dows = parse_cron_field(parts[4], 0, 7, true)?;
        let expr = Self { minutes, hours, doms, months, dows, dom_any, dow_any };
        // Fail closed on impossible calendar dates (e.g. Feb 31).
        let probe = Timestamp::from_str("2026-01-01T00:00:00Z").unwrap_or_else(|_| Timestamp::now());
        expr.next_fire_after(probe)
            .context("cron expression has no valid calendar fire date within 4 years")?;
        Ok(expr)
    }

    /// Computes the next UTC fire timestamp strictly after `after`.
    pub fn next_fire_after(&self, after: Timestamp) -> Result<Timestamp> {
        let mut dt = Offset::UTC.to_datetime(after);
        // Advance strictly to the next minute boundary (seconds/subsec zeroed).
        let mut year = dt.year();
        let mut month = dt.month() as u8;
        let mut day = dt.day() as u8;
        let mut hour = dt.hour() as u8;
        let mut minute = dt.minute() as u8;
        // Always step at least +1 minute past `after`.
        minute += 1;
        if minute >= 60 {
            minute = 0;
            hour += 1;
            if hour >= 24 {
                hour = 0;
                advance_day(&mut year, &mut month, &mut day);
            }
        }
        let max_year = year + 5;
        while year <= max_year {
            if !self.months.contains(&month) {
                if let Some(&next_m) = self.months.iter().find(|&&m| m > month) {
                    month = next_m;
                } else {
                    year += 1;
                    month = self.months[0];
                }
                day = 1;
                hour = 0;
                minute = 0;
                continue;
            }
            let dim = days_in_month(year, month);
            if day > dim {
                day = 1;
                month += 1;
                if month > 12 {
                    month = 1;
                    year += 1;
                }
                hour = 0;
                minute = 0;
                continue;
            }
            dt = jiff::civil::date(year, month as i8, day as i8).at(hour as i8, minute as i8, 0, 0);
            let dow = (dt.weekday().to_sunday_zero_offset()) as u8;
            let dom_ok = self.doms.contains(&day);
            let dow_ok = self.dows.contains(&dow);
            let day_matches = match (self.dom_any, self.dow_any) {
                (true, true) => true,
                (false, true) => dom_ok,
                (true, false) => dow_ok,
                // Standard Vixie cron semantics: when both dom and dow are restricted, either matches.
                (false, false) => dom_ok || dow_ok,
            };
            if !day_matches {
                advance_day(&mut year, &mut month, &mut day);
                hour = 0;
                minute = 0;
                continue;
            }
            if !self.hours.contains(&hour) {
                if let Some(&next_h) = self.hours.iter().find(|&&h| h > hour) {
                    hour = next_h;
                    minute = 0;
                } else {
                    advance_day(&mut year, &mut month, &mut day);
                    hour = 0;
                    minute = 0;
                }
                continue;
            }
            if !self.minutes.contains(&minute) {
                if let Some(&next_min) = self.minutes.iter().find(|&&m| m > minute) {
                    minute = next_min;
                } else {
                    hour += 1;
                    minute = 0;
                    if hour >= 24 {
                        hour = 0;
                        advance_day(&mut year, &mut month, &mut day);
                    }
                }
                continue;
            }
            let cand = Offset::UTC
                .to_timestamp(
                    jiff::civil::date(year, month as i8, day as i8).at(hour as i8, minute as i8, 0, 0),
                )
                .context("build UTC cron timestamp")?;
            if cand > after {
                return Ok(cand);
            }
            minute += 1;
            if minute >= 60 {
                minute = 0;
                hour += 1;
                if hour >= 24 {
                    hour = 0;
                    advance_day(&mut year, &mut month, &mut day);
                }
            }
        }
        bail!("cron expression did not match any date within 4 years")
    }
}

fn is_leap_year(year: i16) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

fn days_in_month(year: i16, month: u8) -> u8 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => if is_leap_year(year) { 29 } else { 28 },
        _ => 30,
    }
}

fn advance_day(year: &mut i16, month: &mut u8, day: &mut u8) {
    *day += 1;
    if *day > days_in_month(*year, *month) {
        *day = 1;
        *month += 1;
        if *month > 12 {
            *month = 1;
            *year += 1;
        }
    }
}

fn parse_cron_field(field: &str, min: u8, max: u8, wrap_sunday: bool) -> Result<Vec<u8>> {
    if field.trim().is_empty() {
        bail!("empty cron field");
    }
    let mut vals = std::collections::BTreeSet::new();
    for part in field.split(',') {
        let (range_part, step) = match part.split_once('/') {
            Some((r, s)) => {
                let st: u8 = s.parse().with_context(|| format!("invalid cron step '{s}'"))?;
                if st == 0 {
                    bail!("cron step must be >= 1");
                }
                (r, st)
            }
            None => (part, 1),
        };
        let (start, end) = if range_part == "*" {
            (min, if wrap_sunday { 6 } else { max })
        } else if let Some((a, b)) = range_part.split_once('-') {
            let s: u8 = a.parse().with_context(|| format!("invalid cron range start '{a}'"))?;
            let e: u8 = b.parse().with_context(|| format!("invalid cron range end '{b}'"))?;
            if s < min || e > max || s > e {
                bail!("cron range '{range_part}' out of bounds {min}..={max}");
            }
            (s, e)
        } else {
            let v: u8 = range_part.parse().with_context(|| format!("invalid cron value '{range_part}'"))?;
            if v < min || v > max {
                bail!("cron value '{v}' out of bounds {min}..={max}");
            }
            if step == 1 {
                (v, v)
            } else {
                (v, if wrap_sunday { 6 } else { max })
            }
        };
        let mut cur = start;
        while cur <= end {
            vals.insert(if wrap_sunday && cur == 7 { 0 } else { cur });
            match cur.checked_add(step) {
                Some(n) => cur = n,
                None => break,
            }
        }
    }
    if vals.is_empty() {
        bail!("cron field '{field}' matched no values");
    }
    Ok(vals.into_iter().collect())
}

fn jitter_delay(base: Duration, exact_timing: bool) -> Duration {
    if exact_timing {
        return base;
    }
    let base_ms = base.as_millis().min(u64::MAX as u128) as u64;
    let cap = (base_ms / 10).min(MAX_JITTER_MS);
    if cap == 0 {
        return base;
    }
    let extra = fastrand::u64(0..=cap);
    base + Duration::from_millis(extra)
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct PersistedSchedules {
    #[serde(default)]
    entries: Vec<ScheduleEntry>,
}

/// Locked atomic persistence store for standing `is_daemon` schedules (`<data_dir>/schedules.json`).
#[derive(Debug, Clone)]
pub struct ScheduleStore {
    data_dir: PathBuf,
}

impl ScheduleStore {
    pub fn new(data_dir: PathBuf) -> Self {
        Self { data_dir }
    }

    pub fn path(&self) -> PathBuf {
        self.data_dir.join("schedules.json")
    }

    fn lock_file(&self) -> Result<fs::File> {
        fs::create_dir_all(&self.data_dir)?;
        let f = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(self.data_dir.join(".schedules.lock"))?;
        f.lock().context("lock schedules store")?;
        Ok(f)
    }

    fn load_unlocked(&self) -> PersistedSchedules {
        let p = self.path();
        let Ok(raw) = fs::read_to_string(&p) else {
            return PersistedSchedules::default();
        };
        serde_json::from_str(&raw).unwrap_or_default()
    }

    fn save_unlocked(&self, data: &PersistedSchedules) -> Result<()> {
        let bytes = serde_json::to_vec_pretty(data)?;
        atomic_write_private(self.path(), &bytes)
    }

    pub fn list_all(&self) -> Result<Vec<ScheduleEntry>> {
        let _lock = self.lock_file()?;
        Ok(self.load_unlocked().entries)
    }

    pub fn upsert(&self, entry: ScheduleEntry) -> Result<()> {
        let _lock = self.lock_file()?;
        let mut data = self.load_unlocked();
        let ev_id = entry.id.clone();
        let ev_kind = format!("{:?}", entry.trigger);
        let ev_conv = entry.conversation_id.clone();
        data.entries.retain(|e| e.id != entry.id);
        data.entries.push(entry);
        let res = self.save_unlocked(&data);
        if res.is_ok() {
            crate::system_log::emit(
                None,
                ev_conv.as_deref(),
                crate::system_log::SystemEventKind::ScheduleEvent {
                    action: "upsert".into(),
                    schedule_id: ev_id,
                    kind: ev_kind,
                    detail: String::new(),
                },
            );
        }
        res
    }

    pub fn remove(&self, id: &str) -> Result<bool> {
        let _lock = self.lock_file()?;
        let mut data = self.load_unlocked();
        let before = data.entries.len();
        data.entries.retain(|e| e.id != id);
        let removed = data.entries.len() < before;
        if removed {
            self.save_unlocked(&data)?;
            crate::system_log::emit(
                None,
                None,
                crate::system_log::SystemEventKind::ScheduleEvent {
                    action: "cancel".into(),
                    schedule_id: id.into(),
                    kind: "daemon".into(),
                    detail: "removed".into(),
                },
            );
        }
        Ok(removed)
    }

    /// Evaluates persisted daemon schedules due at `now_ms`, advances/removes them atomically,
    /// and returns the fired entries.
    pub fn pop_due_daemons(&self, now_ms: i64) -> Result<Vec<ScheduleEntry>> {
        let _lock = self.lock_file()?;
        let mut data = self.load_unlocked();
        let mut fired = Vec::new();
        let mut kept = Vec::with_capacity(data.entries.len());
        let now_ts = Timestamp::from_millisecond(now_ms).unwrap_or_else(|_| Timestamp::now());
        for mut e in data.entries {
            if e.next_fire_ms > now_ms {
                kept.push(e);
                continue;
            }
            e.iterations_fired += 1;
            fired.push(e.clone());
            if let ScheduleTrigger::Cron {
                ref expression,
                exact_timing,
                max_iterations,
            } = e.trigger
            {
                let exhausted = max_iterations.is_some_and(|m| e.iterations_fired >= m);
                if !exhausted && let Ok(expr) = CronExpr::parse(expression)
                    && let Ok(next_ts) = expr.next_fire_after(now_ts)
                {
                    let delta = Duration::from_millis((next_ts.as_millisecond() - now_ms).max(1) as u64);
                    let jittered = jitter_delay(delta, exact_timing);
                    e.next_fire_ms = now_ms + jittered.as_millis().min(i64::MAX as u128) as i64;
                    kept.push(e);
                }
            }
        }
        if !fired.is_empty() {
            data.entries = kept;
            self.save_unlocked(&data)?;
        }
        Ok(fired)
    }
}

struct LiveSlot {
    entry: ScheduleEntry,
    handle: JoinHandle<()>,
    active: Arc<AtomicBool>,
}

/// Per-agent async scheduler managing live one-shot timers, wall-clock wakes, and recurring crons.
/// Non-daemon schedules are cancelled automatically on `Drop`.
pub struct ScheduleManager {
    store: ScheduleStore,
    owner_role: String,
    conversation_id: Option<String>,
    workspace_dir: Option<String>,
    allow_daemon: bool,
    next_id: AtomicUsize,
    slots: HashMap<String, LiveSlot>,
    tx: mpsc::UnboundedSender<ScheduleNotification>,
    rx: mpsc::UnboundedReceiver<ScheduleNotification>,
}

impl ScheduleManager {
    pub fn new(
        data_dir: PathBuf,
        owner_role: impl Into<String>,
        conversation_id: Option<String>,
        workspace_dir: Option<String>,
        allow_daemon: bool,
    ) -> Self {
        let (tx, rx) = mpsc::unbounded_channel();
        Self {
            store: ScheduleStore::new(data_dir),
            owner_role: owner_role.into(),
            conversation_id,
            workspace_dir,
            allow_daemon,
            next_id: AtomicUsize::new(1),
            slots: HashMap::new(),
            tx,
            rx,
        }
    }

    pub fn active_count(&self) -> usize {
        self.slots.values().filter(|s| s.active.load(Ordering::Relaxed)).count()
    }

    pub fn drain_fired(&mut self) -> Vec<ScheduleNotification> {
        let mut out = Vec::new();
        while let Ok(n) = self.rx.try_recv() {
            out.push(n);
        }
        self.prune_inactive();
        out
    }

    pub async fn wait_for_next(&mut self) -> Option<ScheduleNotification> {
        if let Ok(n) = self.rx.try_recv() {
            self.prune_inactive();
            return Some(n);
        }
        if self.active_count() == 0 {
            return None;
        }
        let n = self.rx.recv().await;
        self.prune_inactive();
        n
    }

    /// Cancels active one-shot timers whose `timer_condition` matches `"any"` or `sender`.
    pub fn notify_event(&mut self, sender: &str) -> Vec<String> {
        let matched: Vec<String> = self
            .slots
            .iter()
            .filter(|(_, s)| {
                s.active.load(Ordering::Relaxed)
                    && !matches!(s.entry.trigger, ScheduleTrigger::Cron { .. })
                    && (s.entry.timer_condition == "any" || s.entry.timer_condition == sender)
            })
            .map(|(id, _)| id.clone())
            .collect();
        for id in &matched {
            if let Some(slot) = self.slots.remove(id) {
                slot.active.store(false, Ordering::Relaxed);
                slot.handle.abort();
            }
        }
        matched
    }

    pub fn cancel_all(&mut self) {
        for (_, slot) in self.slots.drain() {
            slot.active.store(false, Ordering::Relaxed);
            slot.handle.abort();
        }
    }

    fn prune_inactive(&mut self) {
        self.slots.retain(|_, s| s.active.load(Ordering::Relaxed));
    }

    pub fn handle_tool_call(&mut self, raw_args: &str) -> String {
        self.prune_inactive();
        let Ok(v) = extract_json_value(raw_args) else {
            return "schedule error: invalid JSON arguments.".into();
        };
        let action = v.get("action").and_then(|x| x.as_str()).unwrap_or("");
        match action {
            "list" => self.format_list(),
            "cancel" => {
                let id = v.get("schedule_id").and_then(|x| x.as_str()).unwrap_or("").trim();
                if id.is_empty() {
                    return "schedule error: `schedule_id` is required for action='cancel'.".into();
                }
                self.cancel_by_id(id)
            }
            "set" => match self.create_from_json(&v) {
                Ok(msg) => msg,
                Err(e) => format!("schedule error: {e}"),
            },
            other => format!("schedule error: unknown action '{other}' (expected 'set', 'list', or 'cancel')."),
        }
    }

    fn format_list(&self) -> String {
        let mut lines = Vec::new();
        for slot in self.slots.values() {
            if !slot.active.load(Ordering::Relaxed) {
                continue;
            }
            lines.push(format_entry_line(&slot.entry));
        }
        if self.allow_daemon
            && let Ok(persisted) = self.store.list_all()
        {
            for e in persisted {
                if !self.slots.contains_key(&e.id) {
                    lines.push(format_entry_line(&e));
                }
            }
        }
        lines.sort();
        if lines.is_empty() {
            "No active schedules.".into()
        } else {
            lines.join("\n")
        }
    }

    fn cancel_by_id(&mut self, id: &str) -> String {
        let mut removed = false;
        if let Some(slot) = self.slots.remove(id) {
            slot.active.store(false, Ordering::Relaxed);
            slot.handle.abort();
            removed = true;
        }
        if self.allow_daemon && self.store.remove(id).unwrap_or(false) {
            removed = true;
        }
        if removed {
            format!("ok (cancelled {id})")
        } else {
            format!("schedule not found: {id}")
        }
    }

    fn create_from_json(&mut self, v: &serde_json::Value) -> Result<String> {
        let duration_sec = v.get("duration_sec").and_then(|x| x.as_u64());
        let wake_at = v
            .get("wake_at")
            .and_then(|x| x.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let cron = v
            .get("cron")
            .and_then(|x| x.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty());

        let count = usize::from(duration_sec.is_some())
            + usize::from(wake_at.is_some())
            + usize::from(cron.is_some());
        if count != 1 {
            bail!("provide exactly one of `duration_sec`, `wake_at`, or `cron`");
        }

        let prompt = v
            .get("prompt")
            .and_then(|x| x.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| anyhow!("non-empty `prompt` is required"))?;
        if prompt.chars().count() > MAX_PROMPT_CHARS {
            bail!("`prompt` exceeds {MAX_PROMPT_CHARS} chars");
        }

        let is_daemon = v.get("is_daemon").and_then(|x| x.as_bool()).unwrap_or(false);
        if is_daemon && !self.allow_daemon {
            bail!("`is_daemon: true` is restricted to Companion; omit or set false");
        }
        if is_daemon && duration_sec.is_some() {
            bail!("`is_daemon: true` is only supported for `cron` or `wake_at` schedules");
        }

        let timer_condition = v
            .get("timer_condition")
            .and_then(|x| x.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("never")
            .to_string();
        let max_iterations = v.get("max_iterations").and_then(|x| x.as_u64()).map(|n| n as usize);
        let exact_timing = v.get("exact_timing").and_then(|x| x.as_bool()).unwrap_or(false);

        if cron.is_some() && timer_condition != "never" {
            bail!("`timer_condition` is only valid for one-shot timers (`duration_sec`/`wake_at`)");
        }
        if cron.is_none() && (max_iterations.is_some() || exact_timing) {
            bail!("`max_iterations` and `exact_timing` are only valid for `cron` schedules");
        }
        if max_iterations == Some(0) {
            bail!("`max_iterations` must be >= 1");
        }
        if self.active_count() >= MAX_ACTIVE_SCHEDULES {
            bail!("maximum of {MAX_ACTIVE_SCHEDULES} concurrent active schedules reached");
        }

        let now = Timestamp::now();
        let now_ms = now.as_millisecond();
        let (trigger, first_delay, next_fire_ms) = if let Some(secs) = duration_sec {
            if secs == 0 || secs > MAX_DURATION_SECS {
                bail!("`duration_sec` must be between 1 and {MAX_DURATION_SECS}");
            }
            let fire_ms = now_ms + (secs as i64) * 1000;
            (
                ScheduleTrigger::Duration {
                    duration_sec: secs,
                    fire_at_ms: fire_ms,
                },
                Duration::from_secs(secs),
                fire_ms,
            )
        } else if let Some(ts_str) = wake_at {
            let target = Timestamp::from_str(ts_str)
                .with_context(|| format!("invalid RFC3339 `wake_at` timestamp '{ts_str}'"))?;
            let diff_ms = target.as_millisecond() - now_ms;
            if diff_ms <= 0 {
                bail!("`wake_at` must be strictly in the future");
            }
            (
                ScheduleTrigger::WakeAt {
                    wake_at: target.to_string(),
                    fire_at_ms: target.as_millisecond(),
                },
                Duration::from_millis(diff_ms as u64),
                target.as_millisecond(),
            )
        } else {
            let expr_str = cron.unwrap();
            let parsed = CronExpr::parse(expr_str)?;
            let next_ts = parsed.next_fire_after(now)?;
            let base_delay = Duration::from_millis((next_ts.as_millisecond() - now_ms).max(1) as u64);
            let delay = jitter_delay(base_delay, exact_timing);
            let fire_ms = now_ms + delay.as_millis().min(i64::MAX as u128) as i64;
            (
                ScheduleTrigger::Cron {
                    expression: expr_str.to_string(),
                    exact_timing,
                    max_iterations,
                },
                delay,
                fire_ms,
            )
        };

        let seq = self.next_id.fetch_add(1, Ordering::Relaxed);
        let id = if is_daemon {
            format!("sched-d-{}-{seq}", now_ms % 1_000_000)
        } else {
            format!("sched-{seq}")
        };
        let entry = ScheduleEntry {
            id: id.clone(),
            owner_role: self.owner_role.clone(),
            conversation_id: self.conversation_id.clone(),
            workspace_dir: self.workspace_dir.clone(),
            trigger: trigger.clone(),
            prompt: prompt.to_string(),
            timer_condition,
            is_daemon,
            created_at_ms: now_ms,
            next_fire_ms,
            iterations_fired: 0,
        };

        let next_utc = Timestamp::from_millisecond(next_fire_ms)
            .map(|t| t.to_string())
            .unwrap_or_else(|_| next_fire_ms.to_string());

        if is_daemon {
            self.store.upsert(entry)?;
            return Ok(format!("ok ({id}, daemon persisted, next={next_utc})"));
        }

        let active = Arc::new(AtomicBool::new(true));
        let active_c = Arc::clone(&active);
        let tx = self.tx.clone();
        let id_c = id.clone();
        let prompt_c = prompt.to_string();
        let trigger_c = trigger.clone();

        let handle = tokio::spawn(async move {
            match trigger_c {
                ScheduleTrigger::Duration { .. } | ScheduleTrigger::WakeAt { .. } => {
                    tokio::time::sleep(first_delay).await;
                    if active_c.swap(false, Ordering::Relaxed) {
                        let _ = tx.send(ScheduleNotification {
                            schedule_id: id_c,
                            prompt: prompt_c,
                            iteration: 1,
                            is_daemon: false,
                            remaining: Some(0),
                        });
                    }
                }
                ScheduleTrigger::Cron {
                    expression,
                    exact_timing,
                    max_iterations,
                } => {
                    let Ok(parsed) = CronExpr::parse(&expression) else {
                        active_c.store(false, Ordering::Relaxed);
                        return;
                    };
                    let mut delay = first_delay;
                    let mut iter = 0usize;
                    loop {
                        tokio::time::sleep(delay).await;
                        if !active_c.load(Ordering::Relaxed) {
                            break;
                        }
                        iter += 1;
                        let remaining = max_iterations.map(|m| m.saturating_sub(iter));
                        let _ = tx.send(ScheduleNotification {
                            schedule_id: id_c.clone(),
                            prompt: prompt_c.clone(),
                            iteration: iter,
                            is_daemon: false,
                            remaining,
                        });
                        if max_iterations.is_some_and(|m| iter >= m) {
                            active_c.store(false, Ordering::Relaxed);
                            break;
                        }
                        let now = Timestamp::now();
                        let Ok(next_ts) = parsed.next_fire_after(now) else {
                            active_c.store(false, Ordering::Relaxed);
                            break;
                        };
                        let base = Duration::from_millis((next_ts.as_millisecond() - now.as_millisecond()).max(1) as u64);
                        delay = jitter_delay(base, exact_timing);
                    }
                }
            }
        });

        self.slots.insert(id.clone(), LiveSlot { entry, handle, active });
        Ok(format!("ok ({id}, next={next_utc})"))
    }
}

impl Drop for ScheduleManager {
    fn drop(&mut self) {
        self.cancel_all();
    }
}

pub fn format_entry_line(e: &ScheduleEntry) -> String {
    let kind = match &e.trigger {
        ScheduleTrigger::Duration { duration_sec, .. } => format!("timer({duration_sec}s)"),
        ScheduleTrigger::WakeAt { wake_at, .. } => format!("wake_at({wake_at})"),
        ScheduleTrigger::Cron { expression, max_iterations, exact_timing } => {
            let max_s = max_iterations.map(|m| format!(" max={m}")).unwrap_or_default();
            let ex_s = if *exact_timing { " exact" } else { "" };
            format!("cron('{expression}'{max_s}{ex_s})")
        }
    };
    let next = Timestamp::from_millisecond(e.next_fire_ms)
        .map(|t| t.to_string())
        .unwrap_or_else(|_| e.next_fire_ms.to_string());
    let scope = if e.is_daemon { "daemon" } else { "session" };
    let preview: String = e.prompt.chars().take(72).collect();
    format!("- {} [{} · {} · next={}] {}", e.id, scope, kind, next, preview)
}
