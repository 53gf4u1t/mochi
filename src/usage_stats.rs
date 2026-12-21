//! Incremental usage statistics store (`usage.db`), streak/peak/model metrics, and activity heatmap.

use crate::{
    archive::{conversation_archive_path, read_archived_conversation_meta},
    fs_util::{lock_file, now_unix_ms},
    session::{ConversationMeta, SessionStore},
    system_log::{SystemEvent, SystemEventKind, default_log_path, now_utc_ms_and_iso},
};
use anyhow::{Context, Result, bail};
use jiff::{Span, Timestamp, civil::Date, tz::Offset};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fs::{self, File, OpenOptions},
    io::{BufRead, BufReader, Read, Seek, SeekFrom},
    path::{Path, PathBuf},
};

pub const MAX_LINE_BYTES: usize = 2 * 1024 * 1024;
const DISCARD_CHUNK_BYTES: usize = 8192;
const MAX_META_READ_BYTES: u64 = 2 * 1024 * 1024;
pub const HEATMAP_WEEKS: usize = 52;

const PEAK_CALL_GLOBAL_KEY: &str = "peak_call_tokens";
const PEAK_CALL_PROJ_PREFIX: &str = "peak_call_tokens:";
const PEAK_CALL_DAY_GLOBAL_PREFIX: &str = "peak_call_day\x1f";
const PEAK_CALL_DAY_PROJ_PREFIX: &str = "peak_call_proj_day\x1f";

const MONTH_ABBR: [&str; 12] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SyncStats {
    pub events_processed: usize,
    pub llm_calls_added: usize,
    pub user_messages_added: usize,
    pub skipped_lines: usize,
    pub reset_occurred: bool,
    pub byte_offset: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UsageRange {
    Days7,
    Days30,
    Days90,
    Year1,
    #[default]
    All,
}

impl UsageRange {
    pub fn label(self) -> &'static str {
        match self {
            Self::Days7 => "Last 7d",
            Self::Days30 => "Last 30d",
            Self::Days90 => "Last 90d",
            Self::Year1 => "Last 1y",
            Self::All => "All time",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::Days7 => "7d",
            Self::Days30 => "30d",
            Self::Days90 => "90d",
            Self::Year1 => "1y",
            Self::All => "All",
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "7d" | "7" | "1w" | "week" | "days7" => Ok(Self::Days7),
            "30d" | "30" | "1m" | "month" | "days30" => Ok(Self::Days30),
            "90d" | "90" | "3m" | "quarter" | "days90" => Ok(Self::Days90),
            "1y" | "365d" | "365" | "year" | "year1" => Ok(Self::Year1),
            "all" | "lifetime" | "all-time" | "all_time" => Ok(Self::All),
            other => bail!("invalid usage range '{other}' (expected one of: 7d, 30d, 90d, 1y, all)"),
        }
    }

    pub fn days(self) -> Option<i64> {
        match self {
            Self::Days7 => Some(7),
            Self::Days30 => Some(30),
            Self::Days90 => Some(90),
            Self::Year1 => Some(365),
            Self::All => None,
        }
    }

    pub fn all_variants() -> [Self; 5] {
        [Self::Days7, Self::Days30, Self::Days90, Self::Year1, Self::All]
    }
}

#[derive(Debug, Clone, Default)]
pub struct UsageFilter {
    pub range: UsageRange,
    pub project_id: Option<String>,
    pub scope_label: Option<String>,
    pub today: Option<Date>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DayPeak {
    pub day: String,
    pub total_tokens: u64,
    pub cost_usd: f64,
    pub llm_calls: u64,
    pub top_model: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatRecord {
    pub conversation_id: String,
    pub project_id: String,
    pub title: String,
    pub total_tokens: u64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub user_messages: u64,
    pub llm_calls: u64,
    pub duration_ms: u64,
    pub cost_usd: f64,
    pub day: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CallPeak {
    pub total_tokens: u64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub model: String,
    pub role: String,
    pub day: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelStat {
    pub model: String,
    pub total_tokens: u64,
    pub input_tokens: u64,
    pub cached_tokens: u64,
    pub output_tokens: u64,
    pub reasoning_tokens: u64,
    pub share_pct: f64,
    pub cache_hit_pct: f64,
    pub llm_calls: u64,
    pub cost_usd: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoleStat {
    pub role: String,
    pub total_tokens: u64,
    pub input_tokens: u64,
    pub cached_tokens: u64,
    pub output_tokens: u64,
    pub reasoning_tokens: u64,
    pub share_pct: f64,
    pub cache_hit_pct: f64,
    pub llm_calls: u64,
    pub cost_usd: f64,
    pub active_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HeatmapCell {
    pub date: String,
    pub weekday: u8,
    pub total_tokens: u64,
    pub cost_usd: f64,
    pub llm_calls: u64,
    pub top_model: String,
    pub level: u8,
    pub in_future: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HeatmapGrid {
    pub weeks: usize,
    pub start_date: String,
    pub end_date: String,
    pub cells: Vec<HeatmapCell>,
    pub month_labels: Vec<(usize, String)>,
    pub max_day_tokens: u64,
    pub thresholds: [u64; 4],
}

impl HeatmapGrid {
    pub fn cell(&self, week: usize, weekday: usize) -> Option<&HeatmapCell> {
        if week >= self.weeks || weekday >= 7 {
            return None;
        }
        self.cells.get(week * 7 + weekday)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UsageReport {
    pub range: UsageRange,
    pub range_label: String,
    pub scope_label: String,
    pub project_id: Option<String>,
    pub generated_at_iso: String,
    pub total_tokens: u64,
    pub input_tokens: u64,
    pub cached_tokens: u64,
    pub cache_hit_pct: f64,
    pub output_tokens: u64,
    pub reasoning_tokens: u64,
    pub llm_calls: u64,
    pub cost_usd: f64,
    pub estimated_cache_savings_usd: f64,
    pub active_ms: u64,
    pub active_days: usize,
    pub total_chats: usize,
    pub peak_day: Option<DayPeak>,
    pub peak_chat: Option<ChatRecord>,
    pub peak_call: Option<CallPeak>,
    pub longest_chat_by_tokens: Option<ChatRecord>,
    pub longest_chat_by_turns: Option<ChatRecord>,
    pub current_streak: usize,
    pub longest_streak: usize,
    pub longest_streak_start: Option<String>,
    pub longest_streak_end: Option<String>,
    pub all_time_active_days: usize,
    pub top_models: Vec<ModelStat>,
    pub by_role: Vec<RoleStat>,
    pub heatmap: HeatmapGrid,
}

pub struct UsageStore {
    conn: Connection,
    lock_path: PathBuf,
    tz_offset_secs: Option<i32>,
}

impl UsageStore {
    pub fn open(data_dir: &Path) -> Result<Self> {
        fs::create_dir_all(data_dir)
            .with_context(|| format!("create usage data dir {}", data_dir.display()))?;
        let db_path = data_dir.join("usage.db");
        let lock_path = data_dir.join("usage.db.lock");
        ensure_private_file(&db_path)?;

        let conn = Connection::open(&db_path)
            .with_context(|| format!("open usage db {}", db_path.display()))?;
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             PRAGMA synchronous=NORMAL;
             PRAGMA busy_timeout=5000;
             CREATE TABLE IF NOT EXISTS log_cursor (
                 path TEXT PRIMARY KEY,
                 inode INTEGER NOT NULL,
                 byte_offset INTEGER NOT NULL
             );
             CREATE TABLE IF NOT EXISTS daily_usage (
                 day TEXT NOT NULL,
                 project_id TEXT NOT NULL,
                 model TEXT NOT NULL,
                 role TEXT NOT NULL,
                 llm_calls INTEGER NOT NULL,
                 input_tokens INTEGER NOT NULL,
                 cached_tokens INTEGER NOT NULL,
                 output_tokens INTEGER NOT NULL,
                 reasoning_tokens INTEGER NOT NULL,
                 cost_usd REAL NOT NULL,
                 active_ms INTEGER NOT NULL,
                 PRIMARY KEY(day, project_id, model, role)
             );
             CREATE TABLE IF NOT EXISTS chat_usage (
                 conversation_id TEXT PRIMARY KEY,
                 project_id TEXT NOT NULL,
                 title TEXT NOT NULL,
                 first_ts_ms INTEGER NOT NULL,
                 last_ts_ms INTEGER NOT NULL,
                 user_messages INTEGER NOT NULL,
                 llm_calls INTEGER NOT NULL,
                 input_tokens INTEGER NOT NULL,
                 cached_tokens INTEGER NOT NULL,
                 output_tokens INTEGER NOT NULL,
                 reasoning_tokens INTEGER NOT NULL,
                 cost_usd REAL NOT NULL
             );
             CREATE TABLE IF NOT EXISTS usage_peaks (
                 key TEXT PRIMARY KEY,
                 value_int INTEGER NOT NULL,
                 detail_json TEXT NOT NULL,
                 ts_ms INTEGER NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_daily_usage_project_day
                 ON daily_usage(project_id, day);
             CREATE INDEX IF NOT EXISTS idx_chat_usage_project
                 ON chat_usage(project_id);",
        )
        .context("initialize usage.db schema")?;

        Ok(Self { conn, lock_path, tz_offset_secs: None })
    }

    pub fn sync_from_log(&mut self, log_path: &Path, store: Option<&SessionStore>) -> Result<SyncStats> {
        self.sync_from_log_with_tz(log_path, store, None)
    }

    pub fn sync_from_log_with_tz(
        &mut self,
        log_path: &Path,
        store: Option<&SessionStore>,
        tz_offset_secs: Option<i32>,
    ) -> Result<SyncStats> {
        self.tz_offset_secs = tz_offset_secs;
        let _lock = lock_file(&self.lock_path)?;
        if !log_path.exists() {
            return Ok(SyncStats::default());
        }

        let canon_path = fs::canonicalize(log_path).unwrap_or_else(|_| log_path.to_path_buf());
        let path_key = canon_path.to_string_lossy().into_owned();
        let file = File::open(&canon_path)
            .with_context(|| format!("open system log {}", canon_path.display()))?;
        let meta = file.metadata().with_context(|| format!("stat {}", canon_path.display()))?;
        let file_len = meta.len();
        let cur_inode = file_inode(&meta);

        let stored_cursor: Option<(u64, u64)> = self
            .conn
            .query_row(
                "SELECT inode, byte_offset FROM log_cursor WHERE path = ?1",
                params![&path_key],
                |r| Ok((r.get::<_, i64>(0)?.max(0) as u64, r.get::<_, i64>(1)?.max(0) as u64)),
            )
            .optional()?;

        let mut stats = SyncStats::default();
        let mut start_offset = 0u64;
        if let Some((stored_inode, stored_offset)) = stored_cursor {
            if stored_inode != cur_inode || file_len < stored_offset {
                stats.reset_occurred = true;
                start_offset = 0;
            } else {
                start_offset = stored_offset;
            }
        }

        let tx = self.conn.transaction().context("begin usage sync transaction")?;
        if stats.reset_occurred {
            tx.execute_batch(
                "DELETE FROM daily_usage;
                 DELETE FROM chat_usage;
                 DELETE FROM usage_peaks;
                 DELETE FROM log_cursor;",
            )
            .context("reset rollup tables after log rotation/truncation")?;
        }

        let mut pos = start_offset;
        let mut title_cache: HashMap<(String, String), String> = HashMap::new();

        if start_offset < file_len || stats.reset_occurred || stored_cursor.is_none() {
            let mut reader = BufReader::new(file);
            if start_offset > 0 {
                reader
                    .seek(SeekFrom::Start(start_offset))
                    .with_context(|| format!("seek {} to {start_offset}", canon_path.display()))?;
            }

            let mut upsert_daily = tx.prepare_cached(
                "INSERT INTO daily_usage (
                     day, project_id, model, role, llm_calls,
                     input_tokens, cached_tokens, output_tokens, reasoning_tokens,
                     cost_usd, active_ms
                 ) VALUES (?1, ?2, ?3, ?4, 1, ?5, ?6, ?7, ?8, ?9, ?10)
                 ON CONFLICT(day, project_id, model, role) DO UPDATE SET
                     llm_calls = daily_usage.llm_calls + 1,
                     input_tokens = daily_usage.input_tokens + excluded.input_tokens,
                     cached_tokens = daily_usage.cached_tokens + excluded.cached_tokens,
                     output_tokens = daily_usage.output_tokens + excluded.output_tokens,
                     reasoning_tokens = daily_usage.reasoning_tokens + excluded.reasoning_tokens,
                     cost_usd = daily_usage.cost_usd + excluded.cost_usd,
                     active_ms = daily_usage.active_ms + excluded.active_ms",
            )?;

            let mut upsert_chat = tx.prepare_cached(
                "INSERT INTO chat_usage (
                     conversation_id, project_id, title, first_ts_ms, last_ts_ms,
                     user_messages, llm_calls, input_tokens, cached_tokens,
                     output_tokens, reasoning_tokens, cost_usd
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)
                 ON CONFLICT(conversation_id) DO UPDATE SET
                     project_id = CASE
                         WHEN chat_usage.project_id = '' THEN excluded.project_id
                         ELSE chat_usage.project_id
                     END,
                     title = CASE
                         WHEN (chat_usage.title = '' OR chat_usage.title = 'New Conversation')
                              AND excluded.title != '' THEN excluded.title
                         ELSE chat_usage.title
                     END,
                     first_ts_ms = MIN(chat_usage.first_ts_ms, excluded.first_ts_ms),
                     last_ts_ms = MAX(chat_usage.last_ts_ms, excluded.last_ts_ms),
                     user_messages = chat_usage.user_messages + excluded.user_messages,
                     llm_calls = chat_usage.llm_calls + excluded.llm_calls,
                     input_tokens = chat_usage.input_tokens + excluded.input_tokens,
                     cached_tokens = chat_usage.cached_tokens + excluded.cached_tokens,
                     output_tokens = chat_usage.output_tokens + excluded.output_tokens,
                     reasoning_tokens = chat_usage.reasoning_tokens + excluded.reasoning_tokens,
                     cost_usd = chat_usage.cost_usd + excluded.cost_usd",
            )?;

            let mut upsert_peak = tx.prepare_cached(
                "INSERT INTO usage_peaks (key, value_int, detail_json, ts_ms)
                 VALUES (?1, ?2, ?3, ?4)
                 ON CONFLICT(key) DO UPDATE SET
                     value_int = excluded.value_int,
                     detail_json = excluded.detail_json,
                     ts_ms = excluded.ts_ms
                 WHERE excluded.value_int > usage_peaks.value_int",
            )?;

            let mut buf = Vec::new();
            loop {
                match read_bounded_record(&mut reader, &mut buf, MAX_LINE_BYTES)? {
                    BoundedRecord::Eof => break,
                    BoundedRecord::TooLong { bytes_consumed } => {
                        pos = pos.saturating_add(bytes_consumed);
                        stats.skipped_lines += 1;
                    }
                    BoundedRecord::Line { bytes_consumed, ended_with_nl } => {
                        let decoded = std::str::from_utf8(&buf);
                        let trimmed = match decoded {
                            Ok(s) => s.trim(),
                            Err(_) => {
                                if ended_with_nl {
                                    pos = pos.saturating_add(bytes_consumed);
                                    stats.skipped_lines += 1;
                                    continue;
                                }
                                break;
                            }
                        };
                        if trimmed.is_empty() {
                            if ended_with_nl {
                                pos = pos.saturating_add(bytes_consumed);
                                continue;
                            }
                            break;
                        }
                        let ev = match serde_json::from_str::<SystemEvent>(trimmed) {
                            Ok(ev) => ev,
                            Err(_) => {
                                if ended_with_nl {
                                    pos = pos.saturating_add(bytes_consumed);
                                    stats.skipped_lines += 1;
                                    continue;
                                }
                                // Trailing incomplete line without '\n': leave cursor before it so
                                // concurrent writers finishing the line are ingested cleanly next sync.
                                break;
                            }
                        };

                        pos = pos.saturating_add(bytes_consumed);
                        stats.events_processed += 1;

                        let mut project_id = ev.project_id.as_deref().unwrap_or("").trim().to_string();
                        let mut conv_id_owned = ev
                            .conversation_id
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(str::to_string);
                        let ts_ms_i64 = (ev.ts_ms.min(i64::MAX as u64)) as i64;

                        match &ev.kind {
                            SystemEventKind::LlmCall(call) => {
                                // Ignore pure failed transport/auth calls that consumed zero tokens so
                                // broken credentials never inflate active days, streaks, or call counts.
                                if call.error.is_some()
                                    && call.input_tokens == 0
                                    && call.output_tokens == 0
                                {
                                    continue;
                                }
                                let (sid_pid, sid_cid) =
                                    crate::system_log::parse_session_scope(&call.session_id);
                                if project_id.is_empty()
                                    && let Some(sp) = sid_pid
                                {
                                    project_id = sp.to_string();
                                }
                                if conv_id_owned.is_none()
                                    && let Some(sc) = sid_cid
                                {
                                    conv_id_owned = Some(sc.to_string());
                                }
                                stats.llm_calls_added += 1;
                                let day_date = ts_ms_to_date(ev.ts_ms, tz_offset_secs);
                                let day_str = format_date(day_date);
                                let model = call.model.trim();
                                let model = if model.is_empty() { "unknown" } else { model };
                                let role = normalize_role(&call.session);
                                let in_tok = call.input_tokens.min(i64::MAX as usize) as i64;
                                let cached_tok = call.cached_tokens.min(i64::MAX as usize) as i64;
                                let out_tok = call.output_tokens.min(i64::MAX as usize) as i64;
                                let reas_tok = call.reasoning_tokens.min(i64::MAX as usize) as i64;
                                let cost = sanitize_cost(call.cost_usd);
                                let active_ms = (call.latency_ms.min(i64::MAX as u64)) as i64;

                                upsert_daily.execute(params![
                                    &day_str,
                                    &project_id,
                                    model,
                                    &role,
                                    in_tok,
                                    cached_tok,
                                    out_tok,
                                    reas_tok,
                                    cost,
                                    active_ms,
                                ])?;

                                if let Some(cid) = conv_id_owned.as_deref() {
                                    let title = resolve_chat_title(
                                        store,
                                        &mut title_cache,
                                        &project_id,
                                        cid,
                                    );
                                    upsert_chat.execute(params![
                                        cid,
                                        &project_id,
                                        &title,
                                        ts_ms_i64,
                                        ts_ms_i64,
                                        0i64,
                                        1i64,
                                        in_tok,
                                        cached_tok,
                                        out_tok,
                                        reas_tok,
                                        cost,
                                    ])?;
                                }

                                let call_total =
                                    (call.input_tokens as u64).saturating_add(call.output_tokens as u64);
                                if call_total > 0 {
                                    let peak = CallPeak {
                                        total_tokens: call_total,
                                        input_tokens: call.input_tokens as u64,
                                        output_tokens: call.output_tokens as u64,
                                        model: model.to_string(),
                                        role,
                                        day: day_str.clone(),
                                    };
                                    let detail_json = serde_json::to_string(&peak)?;
                                    let val_i64 = call_total.min(i64::MAX as u64) as i64;
                                    upsert_peak.execute(params![
                                        PEAK_CALL_GLOBAL_KEY,
                                        val_i64,
                                        &detail_json,
                                        ts_ms_i64,
                                    ])?;
                                    let day_global_key =
                                        format!("{PEAK_CALL_DAY_GLOBAL_PREFIX}{day_str}");
                                    upsert_peak.execute(params![
                                        &day_global_key,
                                        val_i64,
                                        &detail_json,
                                        ts_ms_i64,
                                    ])?;
                                    if !project_id.is_empty() {
                                        let proj_key =
                                            format!("{PEAK_CALL_PROJ_PREFIX}{project_id}");
                                        upsert_peak.execute(params![
                                            &proj_key,
                                            val_i64,
                                            &detail_json,
                                            ts_ms_i64,
                                        ])?;
                                        let day_proj_key = format!(
                                            "{PEAK_CALL_DAY_PROJ_PREFIX}{project_id}\x1f{day_str}"
                                        );
                                        upsert_peak.execute(params![
                                            &day_proj_key,
                                            val_i64,
                                            &detail_json,
                                            ts_ms_i64,
                                        ])?;
                                    }
                                }
                            }
                            SystemEventKind::UserMessage { .. } => {
                                stats.user_messages_added += 1;
                                if let Some(cid) = conv_id_owned.as_deref() {
                                    let title = resolve_chat_title(
                                        store,
                                        &mut title_cache,
                                        &project_id,
                                        cid,
                                    );
                                    upsert_chat.execute(params![
                                        cid,
                                        &project_id,
                                        &title,
                                        ts_ms_i64,
                                        ts_ms_i64,
                                        1i64,
                                        0i64,
                                        0i64,
                                        0i64,
                                        0i64,
                                        0i64,
                                        0.0f64,
                                    ])?;
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }

            tx.execute(
                "INSERT INTO log_cursor (path, inode, byte_offset)
                 VALUES (?1, ?2, ?3)
                 ON CONFLICT(path) DO UPDATE SET
                     inode = excluded.inode,
                     byte_offset = excluded.byte_offset",
                params![&path_key, cur_inode as i64, pos as i64],
            )?;
        }

        if let Some(session_store) = store {
            refresh_blank_chat_titles(&tx, session_store, &mut title_cache)?;
        }

        tx.commit().context("commit usage sync transaction")?;
        stats.byte_offset = pos;
        Ok(stats)
    }

    pub fn query_report(&self, filter: &UsageFilter) -> Result<UsageReport> {
        let today = filter.today.unwrap_or_else(|| local_today(self.tz_offset_secs));
        let today_str = format_date(today);
        let project_id = filter
            .project_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);

        let start_date: Option<Date> = filter
            .range
            .days()
            .map(|d| shift_date(today, -(d - 1)));
        let start_day_str = start_date.map(format_date);

        let (
            input_tokens,
            cached_tokens,
            output_tokens,
            reasoning_tokens,
            llm_calls,
            cost_usd,
            active_ms,
            active_days,
        ) = self.query_totals(project_id.as_deref(), start_day_str.as_deref(), &today_str)?;

        let total_tokens = input_tokens.saturating_add(output_tokens);
        let cache_hit_pct = compute_cache_hit_pct(cached_tokens, input_tokens);
        let estimated_cache_savings_usd =
            estimate_cache_savings_usd(input_tokens, cached_tokens, output_tokens, cost_usd);

        let top_models = self.query_models(
            project_id.as_deref(),
            start_day_str.as_deref(),
            &today_str,
            total_tokens,
        )?;
        let by_role = self.query_roles(
            project_id.as_deref(),
            start_day_str.as_deref(),
            &today_str,
            total_tokens,
        )?;
        let peak_day = self.query_peak_day(
            project_id.as_deref(),
            start_day_str.as_deref(),
            &today_str,
        )?;
        let peak_call = self.query_peak_call(
            project_id.as_deref(),
            start_day_str.as_deref(),
            &today_str,
        )?;

        let chats = self.query_chats(project_id.as_deref(), start_date, today)?;
        let total_chats = chats.len();
        let longest_chat_by_tokens = chats
            .iter()
            .filter(|c| c.total_tokens > 0)
            .max_by(|a, b| {
                a.total_tokens
                    .cmp(&b.total_tokens)
                    .then_with(|| a.cost_usd.total_cmp(&b.cost_usd))
                    .then_with(|| a.llm_calls.cmp(&b.llm_calls))
                    .then_with(|| a.day.cmp(&b.day))
            })
            .cloned();
        let peak_chat = longest_chat_by_tokens.clone();
        let longest_chat_by_turns = chats
            .iter()
            .filter(|c| c.user_messages > 0 || c.llm_calls > 0)
            .max_by(|a, b| {
                a.user_messages
                    .cmp(&b.user_messages)
                    .then_with(|| a.duration_ms.cmp(&b.duration_ms))
                    .then_with(|| a.llm_calls.cmp(&b.llm_calls))
                    .then_with(|| a.total_tokens.cmp(&b.total_tokens))
            })
            .cloned();

        let streak = self.query_streaks(project_id.as_deref(), today)?;
        let heatmap = self.build_heatmap(project_id.as_deref(), today)?;

        let scope_label = filter
            .scope_label
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| project_id.clone())
            .unwrap_or_else(|| "All Projects".to_string());
        let (_, generated_at_iso) = now_utc_ms_and_iso();

        Ok(UsageReport {
            range: filter.range,
            range_label: filter.range.label().to_string(),
            scope_label,
            project_id,
            generated_at_iso,
            total_tokens,
            input_tokens,
            cached_tokens,
            cache_hit_pct,
            output_tokens,
            reasoning_tokens,
            llm_calls,
            cost_usd,
            estimated_cache_savings_usd,
            active_ms,
            active_days,
            total_chats,
            peak_day,
            peak_chat,
            peak_call,
            longest_chat_by_tokens,
            longest_chat_by_turns,
            current_streak: streak.current_streak,
            longest_streak: streak.longest_streak,
            longest_streak_start: streak.longest_streak_start,
            longest_streak_end: streak.longest_streak_end,
            all_time_active_days: streak.all_time_active_days,
            top_models,
            by_role,
            heatmap,
        })
    }

    #[allow(clippy::type_complexity)]
    fn query_totals(
        &self,
        project_id: Option<&str>,
        start_day: Option<&str>,
        end_day: &str,
    ) -> Result<(u64, u64, u64, u64, u64, f64, u64, usize)> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT
                 COALESCE(SUM(input_tokens), 0),
                 COALESCE(SUM(cached_tokens), 0),
                 COALESCE(SUM(output_tokens), 0),
                 COALESCE(SUM(reasoning_tokens), 0),
                 COALESCE(SUM(llm_calls), 0),
                 COALESCE(SUM(cost_usd), 0.0),
                 COALESCE(SUM(active_ms), 0),
                 COUNT(DISTINCT CASE WHEN llm_calls > 0 OR (input_tokens + output_tokens) > 0 THEN day END)
             FROM daily_usage
             WHERE (?1 IS NULL OR project_id = ?1)
               AND (?2 IS NULL OR (day >= ?2 AND day <= ?3))",
        )?;
        let row = stmt.query_row(params![project_id, start_day, end_day], |r| {
            Ok((
                nonneg_u64(r.get::<_, i64>(0)?),
                nonneg_u64(r.get::<_, i64>(1)?),
                nonneg_u64(r.get::<_, i64>(2)?),
                nonneg_u64(r.get::<_, i64>(3)?),
                nonneg_u64(r.get::<_, i64>(4)?),
                sanitize_cost(r.get::<_, f64>(5)?),
                nonneg_u64(r.get::<_, i64>(6)?),
                nonneg_u64(r.get::<_, i64>(7)?) as usize,
            ))
        })?;
        Ok(row)
    }

    fn query_models(
        &self,
        project_id: Option<&str>,
        start_day: Option<&str>,
        end_day: &str,
        report_total_tokens: u64,
    ) -> Result<Vec<ModelStat>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT
                 model,
                 SUM(input_tokens) AS in_tok,
                 SUM(cached_tokens) AS cached_tok,
                 SUM(output_tokens) AS out_tok,
                 SUM(reasoning_tokens) AS reas_tok,
                 SUM(llm_calls) AS calls,
                 SUM(cost_usd) AS cost
             FROM daily_usage
             WHERE (?1 IS NULL OR project_id = ?1)
               AND (?2 IS NULL OR (day >= ?2 AND day <= ?3))
             GROUP BY model
             ORDER BY (SUM(input_tokens) + SUM(output_tokens)) DESC, SUM(cost_usd) DESC, SUM(llm_calls) DESC, model ASC",
        )?;
        let rows = stmt.query_map(params![project_id, start_day, end_day], |r| {
            let model: String = r.get(0)?;
            let input_tokens = nonneg_u64(r.get::<_, i64>(1)?);
            let cached_tokens = nonneg_u64(r.get::<_, i64>(2)?);
            let output_tokens = nonneg_u64(r.get::<_, i64>(3)?);
            let reasoning_tokens = nonneg_u64(r.get::<_, i64>(4)?);
            let llm_calls = nonneg_u64(r.get::<_, i64>(5)?);
            let cost_usd = sanitize_cost(r.get::<_, f64>(6)?);
            let total_tokens = input_tokens.saturating_add(output_tokens);
            let share_pct = if report_total_tokens == 0 {
                0.0
            } else {
                (total_tokens as f64 / report_total_tokens as f64) * 100.0
            };
            let cache_hit_pct = compute_cache_hit_pct(cached_tokens, input_tokens);
            Ok(ModelStat {
                model,
                total_tokens,
                input_tokens,
                cached_tokens,
                output_tokens,
                reasoning_tokens,
                share_pct,
                cache_hit_pct,
                llm_calls,
                cost_usd,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>().map_err(Into::into)
    }

    fn query_roles(
        &self,
        project_id: Option<&str>,
        start_day: Option<&str>,
        end_day: &str,
        report_total_tokens: u64,
    ) -> Result<Vec<RoleStat>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT
                 role,
                 SUM(input_tokens) AS in_tok,
                 SUM(cached_tokens) AS cached_tok,
                 SUM(output_tokens) AS out_tok,
                 SUM(reasoning_tokens) AS reas_tok,
                 SUM(llm_calls) AS calls,
                 SUM(cost_usd) AS cost,
                 SUM(active_ms) AS active_ms
             FROM daily_usage
             WHERE (?1 IS NULL OR project_id = ?1)
               AND (?2 IS NULL OR (day >= ?2 AND day <= ?3))
             GROUP BY role
             ORDER BY (SUM(input_tokens) + SUM(output_tokens)) DESC, SUM(cost_usd) DESC, SUM(llm_calls) DESC, role ASC",
        )?;
        let rows = stmt.query_map(params![project_id, start_day, end_day], |r| {
            let role: String = r.get(0)?;
            let input_tokens = nonneg_u64(r.get::<_, i64>(1)?);
            let cached_tokens = nonneg_u64(r.get::<_, i64>(2)?);
            let output_tokens = nonneg_u64(r.get::<_, i64>(3)?);
            let reasoning_tokens = nonneg_u64(r.get::<_, i64>(4)?);
            let llm_calls = nonneg_u64(r.get::<_, i64>(5)?);
            let cost_usd = sanitize_cost(r.get::<_, f64>(6)?);
            let active_ms = nonneg_u64(r.get::<_, i64>(7)?);
            let total_tokens = input_tokens.saturating_add(output_tokens);
            let share_pct = if report_total_tokens == 0 {
                0.0
            } else {
                (total_tokens as f64 / report_total_tokens as f64) * 100.0
            };
            let cache_hit_pct = compute_cache_hit_pct(cached_tokens, input_tokens);
            Ok(RoleStat {
                role,
                total_tokens,
                input_tokens,
                cached_tokens,
                output_tokens,
                reasoning_tokens,
                share_pct,
                cache_hit_pct,
                llm_calls,
                cost_usd,
                active_ms,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>().map_err(Into::into)
    }

    fn query_peak_day(
        &self,
        project_id: Option<&str>,
        start_day: Option<&str>,
        end_day: &str,
    ) -> Result<Option<DayPeak>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT
                 day,
                 SUM(input_tokens + output_tokens) AS tok,
                 SUM(cost_usd) AS cost,
                 SUM(llm_calls) AS calls
             FROM daily_usage
             WHERE (?1 IS NULL OR project_id = ?1)
               AND (?2 IS NULL OR (day >= ?2 AND day <= ?3))
             GROUP BY day
             HAVING SUM(input_tokens + output_tokens) > 0 OR SUM(llm_calls) > 0
             ORDER BY tok DESC, cost DESC, day DESC
             LIMIT 1",
        )?;
        let peak = stmt
            .query_row(params![project_id, start_day, end_day], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    nonneg_u64(r.get::<_, i64>(1)?),
                    sanitize_cost(r.get::<_, f64>(2)?),
                    nonneg_u64(r.get::<_, i64>(3)?),
                ))
            })
            .optional()?;
        let Some((day, total_tokens, cost_usd, llm_calls)) = peak else {
            return Ok(None);
        };
        let top_model: String = self
            .conn
            .prepare_cached(
                "SELECT model
                 FROM daily_usage
                 WHERE day = ?1 AND (?2 IS NULL OR project_id = ?2)
                 GROUP BY model
                 ORDER BY SUM(input_tokens + output_tokens) DESC, SUM(llm_calls) DESC, model ASC
                 LIMIT 1",
            )?
            .query_row(params![&day, project_id], |r| r.get(0))
            .optional()?
            .unwrap_or_default();
        Ok(Some(DayPeak { day, total_tokens, cost_usd, llm_calls, top_model }))
    }

    fn query_peak_call(
        &self,
        project_id: Option<&str>,
        start_day: Option<&str>,
        end_day: &str,
    ) -> Result<Option<CallPeak>> {
        let detail_json: Option<String> = if let Some(sd) = start_day {
            let (lo, hi) = match project_id {
                Some(pid) => (
                    format!("{PEAK_CALL_DAY_PROJ_PREFIX}{pid}\x1f{sd}"),
                    format!("{PEAK_CALL_DAY_PROJ_PREFIX}{pid}\x1f{end_day}"),
                ),
                None => (
                    format!("{PEAK_CALL_DAY_GLOBAL_PREFIX}{sd}"),
                    format!("{PEAK_CALL_DAY_GLOBAL_PREFIX}{end_day}"),
                ),
            };
            let expected_len = lo.len() as i64;
            self.conn
                .prepare_cached(
                    "SELECT detail_json
                     FROM usage_peaks
                     WHERE key >= ?1 AND key <= ?2 AND length(key) = ?3
                     ORDER BY value_int DESC, ts_ms DESC
                     LIMIT 1",
                )?
                .query_row(params![lo, hi, expected_len], |r| r.get(0))
                .optional()?
        } else {
            let key = match project_id {
                Some(pid) => format!("{PEAK_CALL_PROJ_PREFIX}{pid}"),
                None => PEAK_CALL_GLOBAL_KEY.to_string(),
            };
            self.conn
                .prepare_cached("SELECT detail_json FROM usage_peaks WHERE key = ?1")?
                .query_row(params![key], |r| r.get(0))
                .optional()?
        };

        let Some(raw) = detail_json else {
            return Ok(None);
        };
        Ok(serde_json::from_str::<CallPeak>(&raw).ok())
    }

    fn query_chats(
        &self,
        project_id: Option<&str>,
        start_date: Option<Date>,
        today: Date,
    ) -> Result<Vec<ChatRecord>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT
                 conversation_id, project_id, title, first_ts_ms, last_ts_ms,
                 user_messages, llm_calls, input_tokens, output_tokens, cost_usd
             FROM chat_usage
             WHERE (?1 IS NULL OR project_id = ?1)",
        )?;
        let mut out = Vec::new();
        let rows = stmt.query_map(params![project_id], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                nonneg_u64(r.get::<_, i64>(3)?),
                nonneg_u64(r.get::<_, i64>(4)?),
                nonneg_u64(r.get::<_, i64>(5)?),
                nonneg_u64(r.get::<_, i64>(6)?),
                nonneg_u64(r.get::<_, i64>(7)?),
                nonneg_u64(r.get::<_, i64>(8)?),
                sanitize_cost(r.get::<_, f64>(9)?),
            ))
        })?;
        for row in rows {
            let (
                conversation_id,
                proj_id,
                title,
                first_ts_ms,
                last_ts_ms,
                user_messages,
                llm_calls,
                input_tokens,
                output_tokens,
                cost_usd,
            ) = row?;
            let first_day = ts_ms_to_date(first_ts_ms, self.tz_offset_secs);
            let last_day = ts_ms_to_date(last_ts_ms.max(first_ts_ms), self.tz_offset_secs);
            if let Some(sd) = start_date
                && (last_day < sd || first_day > today)
            {
                continue;
            }
            let display_title = if title.trim().is_empty() {
                conversation_id.clone()
            } else {
                title
            };
            out.push(ChatRecord {
                conversation_id,
                project_id: proj_id,
                title: display_title,
                total_tokens: input_tokens.saturating_add(output_tokens),
                input_tokens,
                output_tokens,
                user_messages,
                llm_calls,
                duration_ms: last_ts_ms.saturating_sub(first_ts_ms),
                cost_usd,
                day: format_date(last_day),
            });
        }
        Ok(out)
    }

    fn query_streaks(&self, project_id: Option<&str>, today: Date) -> Result<StreakSummary> {
        let today_str = format_date(today);
        let mut stmt = self.conn.prepare_cached(
            "SELECT DISTINCT day
             FROM daily_usage
             WHERE (?1 IS NULL OR project_id = ?1)
               AND day <= ?2
               AND (llm_calls > 0 OR (input_tokens + output_tokens) > 0)
             ORDER BY day ASC",
        )?;
        let mut dates = BTreeSet::new();
        for row in stmt.query_map(params![project_id, &today_str], |r| r.get::<_, String>(0))? {
            if let Ok(d) = row?.parse::<Date>()
                && d <= today
            {
                dates.insert(d);
            }
        }
        Ok(compute_streaks(&dates, today))
    }

    fn build_heatmap(&self, project_id: Option<&str>, today: Date) -> Result<HeatmapGrid> {
        let today_dow = today.weekday().to_monday_zero_offset() as i64;
        let days_until_sunday = 6 - today_dow;
        let end_date = shift_date(today, days_until_sunday);
        let total_cells = (HEATMAP_WEEKS * 7) as i64;
        let start_date = shift_date(end_date, -(total_cells - 1));
        let start_str = format_date(start_date);
        let today_str = format_date(today);

        // Fetch per-day totals + per-day per-model totals in one query so we compute
        // exact daily sums and top_model without N+1 queries.
        let mut stmt = self.conn.prepare_cached(
            "SELECT
                 day,
                 model,
                 SUM(input_tokens + output_tokens) AS tok,
                 SUM(cost_usd) AS cost,
                 SUM(llm_calls) AS calls
             FROM daily_usage
             WHERE (?1 IS NULL OR project_id = ?1)
               AND day >= ?2 AND day <= ?3
             GROUP BY day, model",
        )?;

        #[derive(Default)]
        struct DayAccum {
            total_tokens: u64,
            cost_usd: f64,
            llm_calls: u64,
            top_model: String,
            top_model_tokens: u64,
        }

        let mut by_day: BTreeMap<String, DayAccum> = BTreeMap::new();
        let rows = stmt.query_map(params![project_id, &start_str, &today_str], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                nonneg_u64(r.get::<_, i64>(2)?),
                sanitize_cost(r.get::<_, f64>(3)?),
                nonneg_u64(r.get::<_, i64>(4)?),
            ))
        })?;
        for row in rows {
            let (day, model, tok, cost, calls) = row?;
            let acc = by_day.entry(day).or_default();
            acc.total_tokens = acc.total_tokens.saturating_add(tok);
            acc.cost_usd += cost;
            acc.llm_calls = acc.llm_calls.saturating_add(calls);
            if tok > acc.top_model_tokens || (acc.top_model.is_empty() && calls > 0) {
                acc.top_model_tokens = tok;
                acc.top_model = model;
            }
        }

        let mut nonzero: Vec<u64> = by_day
            .values()
            .filter(|a| a.total_tokens > 0)
            .map(|a| a.total_tokens)
            .collect();
        nonzero.sort_unstable();
        let max_day_tokens = nonzero.last().copied().unwrap_or(0);
        let thresholds = compute_quartile_thresholds(&nonzero);

        let mut cells = Vec::with_capacity(HEATMAP_WEEKS * 7);
        let mut raw_months: Vec<(usize, i8)> = Vec::new();
        let mut prev_mon_month: Option<i8> = None;

        for idx in 0..(HEATMAP_WEEKS * 7) {
            let date = shift_date(start_date, idx as i64);
            let date_str = format_date(date);
            let weekday = (idx % 7) as u8;
            if weekday == 0 {
                let week = idx / 7;
                let m = date.month();
                if prev_mon_month != Some(m) {
                    raw_months.push((week, m));
                    prev_mon_month = Some(m);
                }
            }
            let in_future = date > today;
            if in_future {
                cells.push(HeatmapCell {
                    date: date_str,
                    weekday,
                    total_tokens: 0,
                    cost_usd: 0.0,
                    llm_calls: 0,
                    top_model: String::new(),
                    level: 0,
                    in_future: true,
                });
            } else if let Some(acc) = by_day.get(&date_str) {
                let level = classify_heatmap_level(acc.total_tokens, &nonzero, &thresholds);
                cells.push(HeatmapCell {
                    date: date_str,
                    weekday,
                    total_tokens: acc.total_tokens,
                    cost_usd: acc.cost_usd,
                    llm_calls: acc.llm_calls,
                    top_model: acc.top_model.clone(),
                    level,
                    in_future: false,
                });
            } else {
                cells.push(HeatmapCell {
                    date: date_str,
                    weekday,
                    total_tokens: 0,
                    cost_usd: 0.0,
                    llm_calls: 0,
                    top_model: String::new(),
                    level: 0,
                    in_future: false,
                });
            }
        }

        // Prevent month label collision at week 0 when week 1 or 2 starts a new month.
        let mut month_labels = Vec::with_capacity(raw_months.len());
        for i in 0..raw_months.len() {
            let (w, m) = raw_months[i];
            if i + 1 < raw_months.len() && raw_months[i + 1].0.saturating_sub(w) < 3 {
                continue;
            }
            let name = MONTH_ABBR
                .get((m - 1).clamp(0, 11) as usize)
                .copied()
                .unwrap_or("???");
            month_labels.push((w, name.to_string()));
        }

        Ok(HeatmapGrid {
            weeks: HEATMAP_WEEKS,
            start_date: start_str,
            end_date: format_date(end_date),
            cells,
            month_labels,
            max_day_tokens,
            thresholds,
        })
    }
}

/// Single entry point for CLI and TUI (`spawn_blocking`): opens `usage.db`,
/// incrementally syncs `<data_dir>/logs/system.jsonl`, and computes the full report.
pub fn load_usage_report(data_dir: &Path, mut filter: UsageFilter) -> Result<UsageReport> {
    let mut store = UsageStore::open(data_dir)?;
    let session_store = SessionStore::new(data_dir.to_path_buf());
    let log_path = default_log_path(data_dir);
    let _ = store.sync_from_log(&log_path, Some(&session_store))?;

    if filter
        .scope_label
        .as_deref()
        .map(str::trim)
        .unwrap_or("")
        .is_empty()
        && let Some(pid) = filter
            .project_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        && is_safe_id(pid)
        && let Ok(meta) = session_store.load_project(pid)
        && !meta.name.trim().is_empty()
    {
        filter.scope_label = Some(meta.name);
    }

    store.query_report(&filter)
}

#[derive(Debug, Default)]
struct StreakSummary {
    current_streak: usize,
    longest_streak: usize,
    longest_streak_start: Option<String>,
    longest_streak_end: Option<String>,
    all_time_active_days: usize,
}

fn compute_streaks(dates: &BTreeSet<Date>, today: Date) -> StreakSummary {
    let all_time_active_days = dates.len();
    if all_time_active_days == 0 {
        return StreakSummary::default();
    }

    let mut longest_len = 0usize;
    let mut longest_start: Option<Date> = None;
    let mut longest_end: Option<Date> = None;

    let mut run_start: Option<Date> = None;
    let mut prev: Option<Date> = None;
    let mut run_len = 0usize;

    for &d in dates {
        if let Some(p) = prev
            && p.tomorrow().ok() == Some(d)
        {
            run_len += 1;
        } else {
            run_start = Some(d);
            run_len = 1;
        }
        prev = Some(d);
        if run_len > longest_len {
            longest_len = run_len;
            longest_start = run_start;
            longest_end = Some(d);
        }
    }

    let current_streak = match prev {
        Some(last) if last == today || Some(last) == today.yesterday().ok() => run_len,
        _ => 0,
    };

    StreakSummary {
        current_streak,
        longest_streak: longest_len,
        longest_streak_start: longest_start.map(format_date),
        longest_streak_end: longest_end.map(format_date),
        all_time_active_days,
    }
}

fn compute_quartile_thresholds(sorted_nonzero: &[u64]) -> [u64; 4] {
    let n = sorted_nonzero.len();
    if n == 0 {
        return [0, 0, 0, 0];
    }
    let min = sorted_nonzero[0];
    let q1 = sorted_nonzero[(n - 1) / 4];
    let q2 = sorted_nonzero[(n - 1) / 2];
    let q3 = sorted_nonzero[((n - 1) * 3) / 4];
    [min, q1, q2, q3]
}

fn classify_heatmap_level(tokens: u64, sorted_nonzero: &[u64], thresholds: &[u64; 4]) -> u8 {
    if tokens == 0 || sorted_nonzero.is_empty() {
        return 0;
    }
    let min = sorted_nonzero[0];
    let max = sorted_nonzero[sorted_nonzero.len() - 1];
    if min == max {
        return 4;
    }
    if tokens <= thresholds[1] {
        1
    } else if tokens <= thresholds[2] {
        2
    } else if tokens <= thresholds[3] {
        3
    } else {
        4
    }
}

enum BoundedRecord {
    Eof,
    Line { bytes_consumed: u64, ended_with_nl: bool },
    TooLong { bytes_consumed: u64 },
}

fn read_bounded_record<R: BufRead>(
    reader: &mut R,
    buf: &mut Vec<u8>,
    max_bytes: usize,
) -> std::io::Result<BoundedRecord> {
    buf.clear();
    let cap = (max_bytes as u64).saturating_add(1);
    let n = reader.by_ref().take(cap).read_until(b'\n', buf)?;
    if n == 0 {
        return Ok(BoundedRecord::Eof);
    }
    let ended_with_nl = buf.ends_with(b"\n");
    if buf.len() <= max_bytes {
        return Ok(BoundedRecord::Line { bytes_consumed: n as u64, ended_with_nl });
    }

    let mut consumed = n as u64;
    buf.clear();
    if !ended_with_nl {
        loop {
            let available = reader.fill_buf()?;
            if available.is_empty() {
                break;
            }
            if let Some(pos) = available.iter().position(|&b| b == b'\n') {
                let take = pos + 1;
                reader.consume(take);
                consumed = consumed.saturating_add(take as u64);
                break;
            }
            let take = available.len().min(DISCARD_CHUNK_BYTES);
            reader.consume(take);
            consumed = consumed.saturating_add(take as u64);
        }
    }
    Ok(BoundedRecord::TooLong { bytes_consumed: consumed })
}

fn ensure_private_file(path: &Path) -> Result<()> {
    let mut opts = OpenOptions::new();
    opts.create(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let _ = opts
        .open(path)
        .with_context(|| format!("create private file {}", path.display()))?;
    Ok(())
}

#[cfg(unix)]
fn file_inode(meta: &fs::Metadata) -> u64 {
    use std::os::unix::fs::MetadataExt;
    meta.ino()
}

#[cfg(not(unix))]
fn file_inode(_meta: &fs::Metadata) -> u64 {
    0
}

fn is_safe_id(id: &str) -> bool {
    !id.is_empty() && !id.contains('/') && !id.contains('\\') && !id.contains("..")
}

fn read_chat_title_no_unpack(store: &SessionStore, pid: &str, cid: &str) -> Option<String> {
    if !is_safe_id(pid) || !is_safe_id(cid) {
        return None;
    }
    let meta_path = store.conversation_meta_path(pid, cid);
    if meta_path.is_file() {
        let file = File::open(&meta_path).ok()?;
        let mut raw = String::new();
        file.take(MAX_META_READ_BYTES).read_to_string(&mut raw).ok()?;
        let meta: ConversationMeta = serde_json::from_str(&raw).ok()?;
        let t = meta.title.trim();
        return (!t.is_empty()).then(|| t.to_string());
    }
    let arc_path = conversation_archive_path(store, pid, cid);
    if arc_path.is_file()
        && let Ok(meta) = read_archived_conversation_meta(&arc_path)
    {
        let t = meta.title.trim();
        return (!t.is_empty()).then(|| t.to_string());
    }
    None
}

fn resolve_chat_title(
    store: Option<&SessionStore>,
    cache: &mut HashMap<(String, String), String>,
    project_id: &str,
    conversation_id: &str,
) -> String {
    let Some(s) = store else {
        return String::new();
    };
    if project_id.is_empty() || conversation_id.is_empty() {
        return String::new();
    }
    let key = (project_id.to_string(), conversation_id.to_string());
    if let Some(cached) = cache.get(&key) {
        return cached.clone();
    }
    let found = read_chat_title_no_unpack(s, project_id, conversation_id).unwrap_or_default();
    cache.insert(key, found.clone());
    found
}

fn refresh_blank_chat_titles(
    tx: &rusqlite::Transaction<'_>,
    store: &SessionStore,
    cache: &mut HashMap<(String, String), String>,
) -> Result<()> {
    let pending: Vec<(String, String)> = {
        let mut stmt = tx.prepare_cached(
            "SELECT conversation_id, project_id
             FROM chat_usage
             WHERE project_id != '' AND (title = '' OR title = 'New Conversation')",
        )?;
        let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?;
        rows.collect::<rusqlite::Result<Vec<_>>>()?
    };

    if pending.is_empty() {
        return Ok(());
    }

    let mut update = tx.prepare_cached(
        "UPDATE chat_usage SET title = ?1 WHERE conversation_id = ?2",
    )?;
    for (cid, pid) in pending {
        let resolved = resolve_chat_title(Some(store), cache, &pid, &cid);
        if !resolved.is_empty() && resolved != "New Conversation" {
            update.execute(params![&resolved, &cid])?;
        }
    }
    Ok(())
}

fn normalize_role(raw: &str) -> String {
    let lower = raw.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return "other".to_string();
    }
    if lower == "companion" || lower.starts_with("companion-") || lower.starts_with("companion_") {
        "companion".to_string()
    } else if lower == "specifier"
        || lower.starts_with("specifier-")
        || lower.starts_with("specifier_")
    {
        "specifier".to_string()
    } else if lower == "exploiter"
        || lower.starts_with("exploiter-")
        || lower.starts_with("exploiter_")
    {
        "exploiter".to_string()
    } else if lower == "executor"
        || lower.starts_with("executor-")
        || lower.starts_with("executor_")
    {
        "executor".to_string()
    } else if lower == "research"
        || lower.starts_with("research-")
        || lower.starts_with("research_")
        || lower.starts_with("web_research")
    {
        "research".to_string()
    } else if lower == "enhancer"
        || lower.starts_with("enhancer-")
        || lower.starts_with("enhancer_")
    {
        "enhancer".to_string()
    } else if lower == "fast_path"
        || lower == "fast-path"
        || lower.starts_with("fast_path")
        || lower.starts_with("fast-path")
    {
        "fast_path".to_string()
    } else {
        lower
    }
}

fn compute_cache_hit_pct(cached_tokens: u64, input_tokens: u64) -> f64 {
    if input_tokens == 0 {
        0.0
    } else {
        ((cached_tokens as f64 / input_tokens as f64) * 100.0).clamp(0.0, 100.0)
    }
}

/// Estimates USD saved by prompt caching assuming cached input tokens are billed at ~10%
/// of the uncached input rate (90% discount), using the observed average cost per billable unit.
fn estimate_cache_savings_usd(
    input_tokens: u64,
    cached_tokens: u64,
    output_tokens: u64,
    cost_usd: f64,
) -> f64 {
    if !cost_usd.is_finite() || cost_usd <= 0.0 || cached_tokens == 0 {
        return 0.0;
    }
    let effective_cached = cached_tokens.min(input_tokens);
    if effective_cached == 0 {
        return 0.0;
    }
    let uncached_input = input_tokens.saturating_sub(effective_cached) as f64;
    let c = effective_cached as f64;
    let out = output_tokens as f64;
    let billable_units = uncached_input + 0.1 * c + out;
    if billable_units <= 0.0 || !billable_units.is_finite() {
        return 0.0;
    }
    let saved = 0.9 * c * (cost_usd / billable_units);
    if saved.is_finite() && saved > 0.0 {
        saved
    } else {
        0.0
    }
}

fn sanitize_cost(v: f64) -> f64 {
    if v.is_finite() && v >= 0.0 { v } else { 0.0 }
}

fn nonneg_u64(v: i64) -> u64 {
    v.max(0) as u64
}

pub(crate) fn format_date(d: Date) -> String {
    format!("{:04}-{:02}-{:02}", d.year(), d.month(), d.day())
}

fn shift_date(base: Date, delta_days: i64) -> Date {
    base.checked_add(Span::new().days(delta_days)).unwrap_or(base)
}

pub fn local_today(tz_offset_secs: Option<i32>) -> Date {
    ts_ms_to_date(now_unix_ms(), tz_offset_secs)
}

pub fn ts_ms_to_date(ts_ms: u64, tz_offset_secs: Option<i32>) -> Date {
    if let Some(off_secs) = tz_offset_secs {
        let clamped = off_secs.clamp(-86_399, 86_399);
        let offset = Offset::from_seconds(clamped).unwrap_or(Offset::UTC);
        return ts_ms_to_date_with_offset(ts_ms, offset);
    }

    #[cfg(unix)]
    {
        if let Some(d) = unix_local_date(ts_ms) {
            return d;
        }
    }

    ts_ms_to_date_with_offset(ts_ms, Offset::UTC)
}

fn ts_ms_to_date_with_offset(ts_ms: u64, offset: Offset) -> Date {
    let ms = (ts_ms.min(i64::MAX as u64)) as i64;
    Timestamp::from_millisecond(ms)
        .map(|ts| offset.to_datetime(ts).date())
        .unwrap_or_else(|_| jiff::civil::date(1970, 1, 1))
}

#[cfg(unix)]
fn unix_local_date(ts_ms: u64) -> Option<Date> {
    let secs = (ts_ms / 1000) as libc::time_t;
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    let res = unsafe { libc::localtime_r(&secs, &mut tm) };
    if res.is_null() {
        return None;
    }
    let year = i16::try_from(tm.tm_year.checked_add(1900)?).ok()?;
    let month = i8::try_from(tm.tm_mon.checked_add(1)?).ok()?;
    let day = i8::try_from(tm.tm_mday).ok()?;
    Date::new(year, month, day).ok()
}
