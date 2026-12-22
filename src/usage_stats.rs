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
use std::{collections::{BTreeMap, BTreeSet, HashMap}, fs::{self, File, OpenOptions}, io::{BufRead, BufReader, Read, Seek, SeekFrom}, path::{Path, PathBuf}};

pub const MAX_LINE_BYTES: usize = 2 * 1024 * 1024;
pub const HEATMAP_WEEKS: usize = 52;
const DISCARD_CHUNK_BYTES: usize = 8192;
const MAX_META_READ_BYTES: u64 = 2 * 1024 * 1024;
const PEAK_CALL_GLOBAL_KEY: &str = "peak_call_tokens";
const PEAK_CALL_PROJ_PREFIX: &str = "peak_call_tokens:";
const PEAK_CALL_DAY_GLOBAL_PREFIX: &str = "peak_call_day\x1f";
const PEAK_CALL_DAY_PROJ_PREFIX: &str = "peak_call_proj_day\x1f";
const MONTH_ABBR: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

const SCHEMA_SQL: &str = "
PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA busy_timeout=5000;
CREATE TABLE IF NOT EXISTS log_cursor (path TEXT PRIMARY KEY, inode INTEGER NOT NULL, byte_offset INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS daily_usage (day TEXT NOT NULL, project_id TEXT NOT NULL, model TEXT NOT NULL, role TEXT NOT NULL, llm_calls INTEGER NOT NULL, input_tokens INTEGER NOT NULL, cached_tokens INTEGER NOT NULL, output_tokens INTEGER NOT NULL, reasoning_tokens INTEGER NOT NULL, cost_usd REAL NOT NULL, active_ms INTEGER NOT NULL, PRIMARY KEY(day, project_id, model, role));
CREATE TABLE IF NOT EXISTS chat_usage (conversation_id TEXT PRIMARY KEY, project_id TEXT NOT NULL, title TEXT NOT NULL, first_ts_ms INTEGER NOT NULL, last_ts_ms INTEGER NOT NULL, user_messages INTEGER NOT NULL, llm_calls INTEGER NOT NULL, input_tokens INTEGER NOT NULL, cached_tokens INTEGER NOT NULL, output_tokens INTEGER NOT NULL, reasoning_tokens INTEGER NOT NULL, cost_usd REAL NOT NULL);
CREATE TABLE IF NOT EXISTS usage_peaks (key TEXT PRIMARY KEY, value_int INTEGER NOT NULL, detail_json TEXT NOT NULL, ts_ms INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS idx_daily_usage_project_day ON daily_usage(project_id, day);
CREATE INDEX IF NOT EXISTS idx_chat_usage_project ON chat_usage(project_id);";

const UPSERT_DAILY_SQL: &str = "INSERT INTO daily_usage (day, project_id, model, role, llm_calls, input_tokens, cached_tokens, output_tokens, reasoning_tokens, cost_usd, active_ms)
VALUES (?1, ?2, ?3, ?4, 1, ?5, ?6, ?7, ?8, ?9, ?10)
ON CONFLICT(day, project_id, model, role) DO UPDATE SET llm_calls = daily_usage.llm_calls + 1, input_tokens = daily_usage.input_tokens + excluded.input_tokens, cached_tokens = daily_usage.cached_tokens + excluded.cached_tokens, output_tokens = daily_usage.output_tokens + excluded.output_tokens, reasoning_tokens = daily_usage.reasoning_tokens + excluded.reasoning_tokens, cost_usd = daily_usage.cost_usd + excluded.cost_usd, active_ms = daily_usage.active_ms + excluded.active_ms";

const UPSERT_CHAT_SQL: &str = "INSERT INTO chat_usage (conversation_id, project_id, title, first_ts_ms, last_ts_ms, user_messages, llm_calls, input_tokens, cached_tokens, output_tokens, reasoning_tokens, cost_usd)
VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)
ON CONFLICT(conversation_id) DO UPDATE SET
    project_id = CASE WHEN chat_usage.project_id = '' THEN excluded.project_id ELSE chat_usage.project_id END,
    title = CASE WHEN (chat_usage.title = '' OR chat_usage.title = 'New Conversation') AND excluded.title != '' THEN excluded.title ELSE chat_usage.title END,
    first_ts_ms = MIN(chat_usage.first_ts_ms, excluded.first_ts_ms), last_ts_ms = MAX(chat_usage.last_ts_ms, excluded.last_ts_ms),
    user_messages = chat_usage.user_messages + excluded.user_messages, llm_calls = chat_usage.llm_calls + excluded.llm_calls,
    input_tokens = chat_usage.input_tokens + excluded.input_tokens, cached_tokens = chat_usage.cached_tokens + excluded.cached_tokens,
    output_tokens = chat_usage.output_tokens + excluded.output_tokens, reasoning_tokens = chat_usage.reasoning_tokens + excluded.reasoning_tokens, cost_usd = chat_usage.cost_usd + excluded.cost_usd";

const UPSERT_PEAK_SQL: &str = "INSERT INTO usage_peaks (key, value_int, detail_json, ts_ms) VALUES (?1, ?2, ?3, ?4)
ON CONFLICT(key) DO UPDATE SET value_int = excluded.value_int, detail_json = excluded.detail_json, ts_ms = excluded.ts_ms WHERE excluded.value_int > usage_peaks.value_int";

const SQL_GROUP_MODELS: &str = "SELECT model, SUM(input_tokens), SUM(cached_tokens), SUM(output_tokens), SUM(reasoning_tokens), SUM(llm_calls), SUM(cost_usd), SUM(active_ms) FROM daily_usage WHERE (?1 IS NULL OR project_id = ?1) AND (?2 IS NULL OR (day >= ?2 AND day <= ?3)) GROUP BY model ORDER BY (SUM(input_tokens) + SUM(output_tokens)) DESC, SUM(cost_usd) DESC, SUM(llm_calls) DESC, model ASC";
const SQL_GROUP_ROLES: &str = "SELECT role, SUM(input_tokens), SUM(cached_tokens), SUM(output_tokens), SUM(reasoning_tokens), SUM(llm_calls), SUM(cost_usd), SUM(active_ms) FROM daily_usage WHERE (?1 IS NULL OR project_id = ?1) AND (?2 IS NULL OR (day >= ?2 AND day <= ?3)) GROUP BY role ORDER BY (SUM(input_tokens) + SUM(output_tokens)) DESC, SUM(cost_usd) DESC, SUM(llm_calls) DESC, role ASC";

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SyncStats { pub events_processed: usize, pub llm_calls_added: usize, pub user_messages_added: usize, pub skipped_lines: usize, pub reset_occurred: bool, pub byte_offset: u64 }

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UsageRange { Days7, Days30, Days90, Year1, #[default] All }

impl UsageRange {
    pub fn label(self) -> &'static str { match self { Self::Days7 => "Last 7d", Self::Days30 => "Last 30d", Self::Days90 => "Last 90d", Self::Year1 => "Last 1y", Self::All => "All time" } }
    pub fn short_label(self) -> &'static str { match self { Self::Days7 => "7d", Self::Days30 => "30d", Self::Days90 => "90d", Self::Year1 => "1y", Self::All => "All" } }
    pub fn days(self) -> Option<i64> { match self { Self::Days7 => Some(7), Self::Days30 => Some(30), Self::Days90 => Some(90), Self::Year1 => Some(365), Self::All => None } }
    pub fn all_variants() -> [Self; 5] { [Self::Days7, Self::Days30, Self::Days90, Self::Year1, Self::All] }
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
}

#[derive(Debug, Clone, Default)]
pub struct UsageFilter { pub range: UsageRange, pub project_id: Option<String>, pub scope_label: Option<String>, pub today: Option<Date> }
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DayPeak { pub day: String, pub total_tokens: u64, pub cost_usd: f64, pub llm_calls: u64, pub top_model: String }
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatRecord {
    pub conversation_id: String, pub project_id: String, pub title: String, pub total_tokens: u64, pub input_tokens: u64,
    pub output_tokens: u64, pub user_messages: u64, pub llm_calls: u64, pub duration_ms: u64, pub cost_usd: f64, pub day: String,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CallPeak { pub total_tokens: u64, pub input_tokens: u64, pub output_tokens: u64, pub model: String, pub role: String, pub day: String }
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelStat {
    pub model: String, pub total_tokens: u64, pub input_tokens: u64, pub cached_tokens: u64, pub output_tokens: u64,
    pub reasoning_tokens: u64, pub share_pct: f64, pub cache_hit_pct: f64, pub llm_calls: u64, pub cost_usd: f64,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoleStat {
    pub role: String, pub total_tokens: u64, pub input_tokens: u64, pub cached_tokens: u64, pub output_tokens: u64,
    pub reasoning_tokens: u64, pub share_pct: f64, pub cache_hit_pct: f64, pub llm_calls: u64, pub cost_usd: f64, pub active_ms: u64,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HeatmapCell {
    pub date: String, pub weekday: u8, pub total_tokens: u64, pub cost_usd: f64,
    pub llm_calls: u64, pub top_model: String, pub level: u8, pub in_future: bool,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HeatmapGrid {
    pub weeks: usize, pub start_date: String, pub end_date: String, pub cells: Vec<HeatmapCell>,
    pub month_labels: Vec<(usize, String)>, pub max_day_tokens: u64, pub thresholds: [u64; 4],
}
impl HeatmapGrid {
    pub fn cell(&self, week: usize, weekday: usize) -> Option<&HeatmapCell> {
        if week >= self.weeks || weekday >= 7 { None } else { self.cells.get(week * 7 + weekday) }
    }
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UsageReport {
    pub range: UsageRange, pub range_label: String, pub scope_label: String, pub project_id: Option<String>, pub generated_at_iso: String,
    pub total_tokens: u64, pub input_tokens: u64, pub cached_tokens: u64, pub cache_hit_pct: f64, pub output_tokens: u64,
    pub reasoning_tokens: u64, pub llm_calls: u64, pub cost_usd: f64, pub estimated_cache_savings_usd: f64, pub active_ms: u64,
    pub active_days: usize, pub total_chats: usize, pub peak_day: Option<DayPeak>, pub peak_chat: Option<ChatRecord>, pub peak_call: Option<CallPeak>,
    pub longest_chat_by_tokens: Option<ChatRecord>, pub longest_chat_by_turns: Option<ChatRecord>,
    pub current_streak: usize, pub longest_streak: usize, pub longest_streak_start: Option<String>, pub longest_streak_end: Option<String>,
    pub all_time_active_days: usize, pub top_models: Vec<ModelStat>, pub by_role: Vec<RoleStat>, pub heatmap: HeatmapGrid,
}

struct UsageTotals { input_tokens: u64, cached_tokens: u64, output_tokens: u64, reasoning_tokens: u64, llm_calls: u64, cost_usd: f64, active_ms: u64, active_days: usize }
pub struct UsageStore { conn: Connection, lock_path: PathBuf, tz_offset_secs: Option<i32> }

impl UsageStore {
    pub fn open(data_dir: &Path) -> Result<Self> {
        fs::create_dir_all(data_dir).with_context(|| format!("create usage data dir {}", data_dir.display()))?;
        let (db_path, lock_path) = (data_dir.join("usage.db"), data_dir.join("usage.db.lock"));
        ensure_private_file(&db_path)?;
        let conn = Connection::open(&db_path).with_context(|| format!("open usage db {}", db_path.display()))?;
        conn.execute_batch(SCHEMA_SQL).context("initialize usage.db schema")?;
        Ok(Self { conn, lock_path, tz_offset_secs: None })
    }

    pub fn sync_from_log(&mut self, log_path: &Path, store: Option<&SessionStore>) -> Result<SyncStats> {
        self.sync_from_log_with_tz(log_path, store, None)
    }

    pub fn sync_from_log_with_tz(&mut self, log_path: &Path, store: Option<&SessionStore>, tz_offset_secs: Option<i32>) -> Result<SyncStats> {
        self.tz_offset_secs = tz_offset_secs;
        let _lock = lock_file(&self.lock_path)?;
        if !log_path.exists() { return Ok(SyncStats::default()); }

        let canon_path = fs::canonicalize(log_path).unwrap_or_else(|_| log_path.to_path_buf());
        let path_key = canon_path.to_string_lossy().into_owned();
        let file = File::open(&canon_path).with_context(|| format!("open system log {}", canon_path.display()))?;
        let meta = file.metadata().with_context(|| format!("stat {}", canon_path.display()))?;
        let (file_len, cur_inode) = (meta.len(), file_inode(&meta));
        let stored_cursor: Option<(u64, u64)> = self.conn.query_row(
            "SELECT inode, byte_offset FROM log_cursor WHERE path = ?1", params![&path_key],
            |r| Ok((nonneg_u64(r.get::<_, i64>(0)?), nonneg_u64(r.get::<_, i64>(1)?))),
        ).optional()?;

        let mut stats = SyncStats::default();
        let start_offset = match stored_cursor {
            Some((inode, offset)) if inode != cur_inode || file_len < offset => { stats.reset_occurred = true; 0 }
            Some((_, offset)) => offset,
            None => 0,
        };
        let tx = self.conn.transaction().context("begin usage sync transaction")?;
        if stats.reset_occurred {
            tx.execute_batch("DELETE FROM daily_usage; DELETE FROM chat_usage; DELETE FROM usage_peaks; DELETE FROM log_cursor;")
                .context("reset rollup tables after log rotation/truncation")?;
        }

        let (mut pos, mut title_cache) = (start_offset, HashMap::new());
        if start_offset < file_len || stats.reset_occurred || stored_cursor.is_none() {
            let mut reader = BufReader::new(file);
            if start_offset > 0 {
                reader.seek(SeekFrom::Start(start_offset)).with_context(|| format!("seek {} to {start_offset}", canon_path.display()))?;
            }
            let (mut upsert_daily, mut upsert_chat, mut upsert_peak) = (tx.prepare_cached(UPSERT_DAILY_SQL)?, tx.prepare_cached(UPSERT_CHAT_SQL)?, tx.prepare_cached(UPSERT_PEAK_SQL)?);
            let mut buf = Vec::new();
            loop {
                match read_bounded_record(&mut reader, &mut buf, MAX_LINE_BYTES)? {
                    BoundedRecord::Eof => break,
                    BoundedRecord::TooLong { bytes_consumed } => { pos = pos.saturating_add(bytes_consumed); stats.skipped_lines += 1; }
                    BoundedRecord::Line { bytes_consumed, ended_with_nl } => {
                        let trimmed = match std::str::from_utf8(&buf) {
                            Ok(s) => s.trim(),
                            Err(_) if ended_with_nl => { pos = pos.saturating_add(bytes_consumed); stats.skipped_lines += 1; continue; }
                            Err(_) => break,
                        };
                        if trimmed.is_empty() {
                            if ended_with_nl { pos = pos.saturating_add(bytes_consumed); continue; }
                            break;
                        }
                        let Ok(ev) = serde_json::from_str::<SystemEvent>(trimmed) else {
                            // Trailing incomplete line without '\n': keep cursor before it for next sync.
                            if ended_with_nl { pos = pos.saturating_add(bytes_consumed); stats.skipped_lines += 1; continue; }
                            break;
                        };
                        pos = pos.saturating_add(bytes_consumed);
                        stats.events_processed += 1;
                        let mut project_id = ev.project_id.as_deref().unwrap_or("").trim().to_string();
                        let mut conv_id = ev.conversation_id.as_deref().map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
                        let ts_ms_i64 = ev.ts_ms.min(i64::MAX as u64) as i64;

                        match &ev.kind {
                            SystemEventKind::LlmCall(call) => {
                                // Ignore pure failed transport/auth calls that consumed zero tokens.
                                if call.error.is_some() && call.input_tokens == 0 && call.output_tokens == 0 { continue; }
                                let (sid_pid, sid_cid) = crate::system_log::parse_session_scope(&call.session_id);
                                if project_id.is_empty() && let Some(sp) = sid_pid { project_id = sp.to_string(); }
                                if conv_id.is_none() && let Some(sc) = sid_cid { conv_id = Some(sc.to_string()); }
                                stats.llm_calls_added += 1;

                                let day_str = format_date(ts_ms_to_date(ev.ts_ms, tz_offset_secs));
                                let model = match call.model.trim() { "" => "unknown", m => m };
                                let role = normalize_role(&call.session);
                                let (in_tok, cached_tok, out_tok, reas_tok) = (
                                    call.input_tokens.min(i64::MAX as usize) as i64, call.cached_tokens.min(i64::MAX as usize) as i64,
                                    call.output_tokens.min(i64::MAX as usize) as i64, call.reasoning_tokens.min(i64::MAX as usize) as i64,
                                );
                                let (cost, active_ms) = (sanitize_cost(call.cost_usd), call.latency_ms.min(i64::MAX as u64) as i64);

                                upsert_daily.execute(params![&day_str, &project_id, model, &role, in_tok, cached_tok, out_tok, reas_tok, cost, active_ms])?;
                                if let Some(cid) = conv_id.as_deref() {
                                    let title = resolve_chat_title(store, &mut title_cache, &project_id, cid);
                                    upsert_chat.execute(params![cid, &project_id, &title, ts_ms_i64, ts_ms_i64, 0i64, 1i64, in_tok, cached_tok, out_tok, reas_tok, cost])?;
                                }
                                let call_total = (call.input_tokens as u64).saturating_add(call.output_tokens as u64);
                                if call_total > 0 {
                                    let peak = CallPeak { total_tokens: call_total, input_tokens: call.input_tokens as u64, output_tokens: call.output_tokens as u64, model: model.to_string(), role, day: day_str.clone() };
                                    let (detail_json, val_i64) = (serde_json::to_string(&peak)?, call_total.min(i64::MAX as u64) as i64);
                                    let mut rec_peak = |k: &str| upsert_peak.execute(params![k, val_i64, &detail_json, ts_ms_i64]);
                                    rec_peak(PEAK_CALL_GLOBAL_KEY)?;
                                    rec_peak(&format!("{PEAK_CALL_DAY_GLOBAL_PREFIX}{day_str}"))?;
                                    if !project_id.is_empty() {
                                        rec_peak(&format!("{PEAK_CALL_PROJ_PREFIX}{project_id}"))?;
                                        rec_peak(&format!("{PEAK_CALL_DAY_PROJ_PREFIX}{project_id}\x1f{day_str}"))?;
                                    }
                                }
                            }
                            SystemEventKind::UserMessage { .. } => {
                                stats.user_messages_added += 1;
                                if let Some(cid) = conv_id.as_deref() {
                                    let title = resolve_chat_title(store, &mut title_cache, &project_id, cid);
                                    upsert_chat.execute(params![cid, &project_id, &title, ts_ms_i64, ts_ms_i64, 1i64, 0i64, 0i64, 0i64, 0i64, 0i64, 0.0f64])?;
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            tx.execute(
                "INSERT INTO log_cursor (path, inode, byte_offset) VALUES (?1, ?2, ?3) ON CONFLICT(path) DO UPDATE SET inode = excluded.inode, byte_offset = excluded.byte_offset",
                params![&path_key, cur_inode as i64, pos as i64],
            )?;
        }

        if let Some(session_store) = store { refresh_blank_chat_titles(&tx, session_store, &mut title_cache)?; }
        tx.commit().context("commit usage sync transaction")?;
        stats.byte_offset = pos;
        Ok(stats)
    }

    pub fn query_report(&self, filter: &UsageFilter) -> Result<UsageReport> {
        let today = filter.today.unwrap_or_else(|| local_today(self.tz_offset_secs));
        let today_str = format_date(today);
        let project_id = filter.project_id.as_deref().map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
        let (pid, start_date) = (project_id.as_deref(), filter.range.days().map(|d| shift_date(today, -(d - 1))));
        let start_day_str = start_date.map(format_date);
        let sd = start_day_str.as_deref();

        let t = self.query_totals(pid, sd, &today_str)?;
        let total_tokens = t.input_tokens.saturating_add(t.output_tokens);
        let cache_hit_pct = compute_cache_hit_pct(t.cached_tokens, t.input_tokens);
        let estimated_cache_savings_usd = estimate_cache_savings_usd(t.input_tokens, t.cached_tokens, t.output_tokens, t.cost_usd);

        let top_models = self.query_grouped(SQL_GROUP_MODELS, pid, sd, &today_str, total_tokens)?.into_iter().map(|r| ModelStat {
            model: r.role, total_tokens: r.total_tokens, input_tokens: r.input_tokens, cached_tokens: r.cached_tokens,
            output_tokens: r.output_tokens, reasoning_tokens: r.reasoning_tokens, share_pct: r.share_pct,
            cache_hit_pct: r.cache_hit_pct, llm_calls: r.llm_calls, cost_usd: r.cost_usd,
        }).collect();
        let by_role = self.query_grouped(SQL_GROUP_ROLES, pid, sd, &today_str, total_tokens)?;
        let (peak_day, peak_call) = (self.query_peak_day(pid, sd, &today_str)?, self.query_peak_call(pid, sd, &today_str)?);

        let chats = self.query_chats(pid, start_date, today)?;
        let total_chats = chats.len();
        let longest_chat_by_tokens = chats.iter().filter(|c| c.total_tokens > 0).max_by(|a, b| {
            a.total_tokens.cmp(&b.total_tokens).then_with(|| a.cost_usd.total_cmp(&b.cost_usd)).then_with(|| a.llm_calls.cmp(&b.llm_calls)).then_with(|| a.day.cmp(&b.day))
        }).cloned();
        let peak_chat = longest_chat_by_tokens.clone();
        let longest_chat_by_turns = chats.iter().filter(|c| c.user_messages > 0 || c.llm_calls > 0).max_by(|a, b| {
            a.user_messages.cmp(&b.user_messages).then_with(|| a.duration_ms.cmp(&b.duration_ms)).then_with(|| a.llm_calls.cmp(&b.llm_calls)).then_with(|| a.total_tokens.cmp(&b.total_tokens))
        }).cloned();

        let (streak, heatmap) = (self.query_streaks(pid, today)?, self.build_heatmap(pid, today)?);
        let scope_label = filter.scope_label.as_deref().map(str::trim).filter(|s| !s.is_empty()).map(str::to_string).or_else(|| project_id.clone()).unwrap_or_else(|| "All Projects".into());
        let (_, generated_at_iso) = now_utc_ms_and_iso();

        Ok(UsageReport {
            range: filter.range, range_label: filter.range.label().into(), scope_label, project_id, generated_at_iso,
            total_tokens, input_tokens: t.input_tokens, cached_tokens: t.cached_tokens, cache_hit_pct, output_tokens: t.output_tokens,
            reasoning_tokens: t.reasoning_tokens, llm_calls: t.llm_calls, cost_usd: t.cost_usd, estimated_cache_savings_usd,
            active_ms: t.active_ms, active_days: t.active_days, total_chats, peak_day, peak_chat, peak_call,
            longest_chat_by_tokens, longest_chat_by_turns, current_streak: streak.current_streak, longest_streak: streak.longest_streak,
            longest_streak_start: streak.longest_streak_start, longest_streak_end: streak.longest_streak_end,
            all_time_active_days: streak.all_time_active_days, top_models, by_role, heatmap,
        })
    }

    fn query_totals(&self, project_id: Option<&str>, start_day: Option<&str>, end_day: &str) -> Result<UsageTotals> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT COALESCE(SUM(input_tokens), 0), COALESCE(SUM(cached_tokens), 0), COALESCE(SUM(output_tokens), 0), COALESCE(SUM(reasoning_tokens), 0), COALESCE(SUM(llm_calls), 0), COALESCE(SUM(cost_usd), 0.0), COALESCE(SUM(active_ms), 0), COUNT(DISTINCT CASE WHEN llm_calls > 0 OR (input_tokens + output_tokens) > 0 THEN day END) FROM daily_usage WHERE (?1 IS NULL OR project_id = ?1) AND (?2 IS NULL OR (day >= ?2 AND day <= ?3))",
        )?;
        stmt.query_row(params![project_id, start_day, end_day], |r| Ok(UsageTotals {
            input_tokens: nonneg_u64(r.get::<_, i64>(0)?), cached_tokens: nonneg_u64(r.get::<_, i64>(1)?),
            output_tokens: nonneg_u64(r.get::<_, i64>(2)?), reasoning_tokens: nonneg_u64(r.get::<_, i64>(3)?),
            llm_calls: nonneg_u64(r.get::<_, i64>(4)?), cost_usd: sanitize_cost(r.get::<_, f64>(5)?),
            active_ms: nonneg_u64(r.get::<_, i64>(6)?), active_days: nonneg_u64(r.get::<_, i64>(7)?) as usize,
        })).map_err(Into::into)
    }

    fn query_grouped(&self, sql: &str, project_id: Option<&str>, start_day: Option<&str>, end_day: &str, report_total: u64) -> Result<Vec<RoleStat>> {
        let mut stmt = self.conn.prepare_cached(sql)?;
        let rows = stmt.query_map(params![project_id, start_day, end_day], |r| {
            let (role, input_tokens, cached_tokens) = (r.get::<_, String>(0)?, nonneg_u64(r.get::<_, i64>(1)?), nonneg_u64(r.get::<_, i64>(2)?));
            let (output_tokens, reasoning_tokens) = (nonneg_u64(r.get::<_, i64>(3)?), nonneg_u64(r.get::<_, i64>(4)?));
            let (llm_calls, cost_usd, active_ms) = (nonneg_u64(r.get::<_, i64>(5)?), sanitize_cost(r.get::<_, f64>(6)?), nonneg_u64(r.get::<_, i64>(7)?));
            let total_tokens = input_tokens.saturating_add(output_tokens);
            let share_pct = if report_total == 0 { 0.0 } else { (total_tokens as f64 / report_total as f64) * 100.0 };
            Ok(RoleStat { role, total_tokens, input_tokens, cached_tokens, output_tokens, reasoning_tokens, share_pct, cache_hit_pct: compute_cache_hit_pct(cached_tokens, input_tokens), llm_calls, cost_usd, active_ms })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>().map_err(Into::into)
    }

    fn query_peak_day(&self, project_id: Option<&str>, start_day: Option<&str>, end_day: &str) -> Result<Option<DayPeak>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT day, SUM(input_tokens + output_tokens) AS tok, SUM(cost_usd) AS cost, SUM(llm_calls) AS calls FROM daily_usage WHERE (?1 IS NULL OR project_id = ?1) AND (?2 IS NULL OR (day >= ?2 AND day <= ?3)) GROUP BY day HAVING SUM(input_tokens + output_tokens) > 0 OR SUM(llm_calls) > 0 ORDER BY tok DESC, cost DESC, day DESC LIMIT 1",
        )?;
        let Some((day, total_tokens, cost_usd, llm_calls)) = stmt.query_row(params![project_id, start_day, end_day], |r| {
            Ok((r.get::<_, String>(0)?, nonneg_u64(r.get::<_, i64>(1)?), sanitize_cost(r.get::<_, f64>(2)?), nonneg_u64(r.get::<_, i64>(3)?)))
        }).optional()? else { return Ok(None); };
        let top_model: String = self.conn.prepare_cached(
            "SELECT model FROM daily_usage WHERE day = ?1 AND (?2 IS NULL OR project_id = ?2) GROUP BY model ORDER BY SUM(input_tokens + output_tokens) DESC, SUM(llm_calls) DESC, model ASC LIMIT 1",
        )?.query_row(params![&day, project_id], |r| r.get(0)).optional()?.unwrap_or_default();
        Ok(Some(DayPeak { day, total_tokens, cost_usd, llm_calls, top_model }))
    }

    fn query_peak_call(&self, project_id: Option<&str>, start_day: Option<&str>, end_day: &str) -> Result<Option<CallPeak>> {
        let detail_json: Option<String> = if let Some(sd) = start_day {
            let (lo, hi) = match project_id {
                Some(pid) => (format!("{PEAK_CALL_DAY_PROJ_PREFIX}{pid}\x1f{sd}"), format!("{PEAK_CALL_DAY_PROJ_PREFIX}{pid}\x1f{end_day}")),
                None => (format!("{PEAK_CALL_DAY_GLOBAL_PREFIX}{sd}"), format!("{PEAK_CALL_DAY_GLOBAL_PREFIX}{end_day}")),
            };
            self.conn.prepare_cached("SELECT detail_json FROM usage_peaks WHERE key >= ?1 AND key <= ?2 AND length(key) = ?3 ORDER BY value_int DESC, ts_ms DESC LIMIT 1")?
                .query_row(params![&lo, &hi, lo.len() as i64], |r| r.get(0)).optional()?
        } else {
            let key = match project_id { Some(pid) => format!("{PEAK_CALL_PROJ_PREFIX}{pid}"), None => PEAK_CALL_GLOBAL_KEY.into() };
            self.conn.prepare_cached("SELECT detail_json FROM usage_peaks WHERE key = ?1")?.query_row(params![key], |r| r.get(0)).optional()?
        };
        Ok(detail_json.and_then(|raw| serde_json::from_str::<CallPeak>(&raw).ok()))
    }

    fn query_chats(&self, project_id: Option<&str>, start_date: Option<Date>, today: Date) -> Result<Vec<ChatRecord>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT conversation_id, project_id, title, first_ts_ms, last_ts_ms, user_messages, llm_calls, input_tokens, output_tokens, cost_usd FROM chat_usage WHERE (?1 IS NULL OR project_id = ?1)",
        )?;
        let rows = stmt.query_map(params![project_id], |r| Ok((
            r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?,
            nonneg_u64(r.get::<_, i64>(3)?), nonneg_u64(r.get::<_, i64>(4)?), nonneg_u64(r.get::<_, i64>(5)?),
            nonneg_u64(r.get::<_, i64>(6)?), nonneg_u64(r.get::<_, i64>(7)?), nonneg_u64(r.get::<_, i64>(8)?), sanitize_cost(r.get::<_, f64>(9)?),
        )))?;
        let mut out = Vec::new();
        for row in rows {
            let (conversation_id, proj_id, title, first_ts_ms, last_ts_ms, user_messages, llm_calls, input_tokens, output_tokens, cost_usd) = row?;
            let (first_day, last_day) = (ts_ms_to_date(first_ts_ms, self.tz_offset_secs), ts_ms_to_date(last_ts_ms.max(first_ts_ms), self.tz_offset_secs));
            if let Some(sd) = start_date && (last_day < sd || first_day > today) { continue; }
            out.push(ChatRecord {
                title: if title.trim().is_empty() { conversation_id.clone() } else { title },
                conversation_id, project_id: proj_id, total_tokens: input_tokens.saturating_add(output_tokens),
                input_tokens, output_tokens, user_messages, llm_calls, duration_ms: last_ts_ms.saturating_sub(first_ts_ms),
                cost_usd, day: format_date(last_day),
            });
        }
        Ok(out)
    }

    fn query_streaks(&self, project_id: Option<&str>, today: Date) -> Result<StreakSummary> {
        let today_str = format_date(today);
        let mut stmt = self.conn.prepare_cached("SELECT DISTINCT day FROM daily_usage WHERE (?1 IS NULL OR project_id = ?1) AND day <= ?2 AND (llm_calls > 0 OR (input_tokens + output_tokens) > 0) ORDER BY day ASC")?;
        let mut dates = BTreeSet::new();
        for row in stmt.query_map(params![project_id, &today_str], |r| r.get::<_, String>(0))? {
            if let Ok(d) = row?.parse::<Date>() && d <= today { dates.insert(d); }
        }
        Ok(compute_streaks(&dates, today))
    }

    fn build_heatmap(&self, project_id: Option<&str>, today: Date) -> Result<HeatmapGrid> {
        let end_date = shift_date(today, 6 - today.weekday().to_monday_zero_offset() as i64);
        let start_date = shift_date(end_date, -((HEATMAP_WEEKS * 7) as i64 - 1));
        let (start_str, today_str) = (format_date(start_date), format_date(today));

        // Fetch per-day per-model totals in one query to compute daily sums and top_model without N+1 queries.
        let mut stmt = self.conn.prepare_cached("SELECT day, model, SUM(input_tokens + output_tokens), SUM(cost_usd), SUM(llm_calls) FROM daily_usage WHERE (?1 IS NULL OR project_id = ?1) AND day >= ?2 AND day <= ?3 GROUP BY day, model")?;
        #[derive(Default)]
        struct DayAccum { total_tokens: u64, cost_usd: f64, llm_calls: u64, top_model: String, top_model_tokens: u64 }
        let mut by_day: BTreeMap<String, DayAccum> = BTreeMap::new();
        for row in stmt.query_map(params![project_id, &start_str, &today_str], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, nonneg_u64(r.get::<_, i64>(2)?), sanitize_cost(r.get::<_, f64>(3)?), nonneg_u64(r.get::<_, i64>(4)?))))? {
            let (day, model, tok, cost, calls) = row?;
            let acc = by_day.entry(day).or_default();
            acc.total_tokens = acc.total_tokens.saturating_add(tok);
            acc.cost_usd += cost;
            acc.llm_calls = acc.llm_calls.saturating_add(calls);
            if tok > acc.top_model_tokens || (acc.top_model.is_empty() && calls > 0) { acc.top_model_tokens = tok; acc.top_model = model; }
        }

        let mut nonzero: Vec<u64> = by_day.values().filter_map(|a| (a.total_tokens > 0).then_some(a.total_tokens)).collect();
        nonzero.sort_unstable();
        let (max_day_tokens, thresholds) = (nonzero.last().copied().unwrap_or(0), compute_quartile_thresholds(&nonzero));

        let (mut cells, mut raw_months, mut prev_mon_month) = (Vec::with_capacity(HEATMAP_WEEKS * 7), Vec::new(), None);
        for idx in 0..(HEATMAP_WEEKS * 7) {
            let date = shift_date(start_date, idx as i64);
            let (date_str, weekday, in_future) = (format_date(date), (idx % 7) as u8, date > today);
            if weekday == 0 && prev_mon_month != Some(date.month()) { raw_months.push((idx / 7, date.month())); prev_mon_month = Some(date.month()); }
            let (total_tokens, cost_usd, llm_calls, top_model, level) = if !in_future && let Some(a) = by_day.get(&date_str) {
                (a.total_tokens, a.cost_usd, a.llm_calls, a.top_model.clone(), classify_heatmap_level(a.total_tokens, &nonzero, &thresholds))
            } else { (0, 0.0, 0, String::new(), 0) };
            cells.push(HeatmapCell { date: date_str, weekday, total_tokens, cost_usd, llm_calls, top_model, level, in_future });
        }

        // Prevent month label collision at week 0 when week 1 or 2 starts a new month.
        let mut month_labels = Vec::with_capacity(raw_months.len());
        for (i, &(w, m)) in raw_months.iter().enumerate() {
            if i + 1 < raw_months.len() && raw_months[i + 1].0.saturating_sub(w) < 3 { continue; }
            month_labels.push((w, MONTH_ABBR.get((m - 1).clamp(0, 11) as usize).copied().unwrap_or("???").to_string()));
        }
        Ok(HeatmapGrid { weeks: HEATMAP_WEEKS, start_date: start_str, end_date: format_date(end_date), cells, month_labels, max_day_tokens, thresholds })
    }
}

/// Single entry point for CLI and TUI (`spawn_blocking`): opens `usage.db`,
/// incrementally syncs `<data_dir>/logs/system.jsonl`, and computes the full report.
pub fn load_usage_report(data_dir: &Path, mut filter: UsageFilter) -> Result<UsageReport> {
    let (mut store, session_store) = (UsageStore::open(data_dir)?, SessionStore::new(data_dir.to_path_buf()));
    let _ = store.sync_from_log(&default_log_path(data_dir), Some(&session_store))?;
    if filter.scope_label.as_deref().map(str::trim).unwrap_or("").is_empty()
        && let Some(pid) = filter.project_id.as_deref().map(str::trim).filter(|s| !s.is_empty())
        && is_safe_id(pid) && let Ok(meta) = session_store.load_project(pid) && !meta.name.trim().is_empty()
    {
        filter.scope_label = Some(meta.name);
    }
    store.query_report(&filter)
}

#[derive(Debug, Default)]
struct StreakSummary { current_streak: usize, longest_streak: usize, longest_streak_start: Option<String>, longest_streak_end: Option<String>, all_time_active_days: usize }

fn compute_streaks(dates: &BTreeSet<Date>, today: Date) -> StreakSummary {
    let all_time_active_days = dates.len();
    if all_time_active_days == 0 { return StreakSummary::default(); }
    let (mut longest_len, mut run_len) = (0usize, 0usize);
    let (mut longest_start, mut longest_end, mut run_start, mut prev): (Option<Date>, Option<Date>, Option<Date>, Option<Date>) = (None, None, None, None);
    for &d in dates {
        if let Some(p) = prev && p.tomorrow().ok() == Some(d) { run_len += 1; } else { run_start = Some(d); run_len = 1; }
        prev = Some(d);
        if run_len > longest_len { longest_len = run_len; longest_start = run_start; longest_end = Some(d); }
    }
    let current_streak = match prev { Some(last) if last == today || Some(last) == today.yesterday().ok() => run_len, _ => 0 };
    StreakSummary { current_streak, longest_streak: longest_len, longest_streak_start: longest_start.map(format_date), longest_streak_end: longest_end.map(format_date), all_time_active_days }
}

fn compute_quartile_thresholds(sorted_nonzero: &[u64]) -> [u64; 4] {
    let n = sorted_nonzero.len();
    if n == 0 { return [0; 4]; }
    [sorted_nonzero[0], sorted_nonzero[(n - 1) / 4], sorted_nonzero[(n - 1) / 2], sorted_nonzero[((n - 1) * 3) / 4]]
}

fn classify_heatmap_level(tokens: u64, sorted_nonzero: &[u64], thresholds: &[u64; 4]) -> u8 {
    if tokens == 0 || sorted_nonzero.is_empty() { return 0; }
    if sorted_nonzero[0] == sorted_nonzero[sorted_nonzero.len() - 1] { return 4; }
    if tokens <= thresholds[1] { 1 } else if tokens <= thresholds[2] { 2 } else if tokens <= thresholds[3] { 3 } else { 4 }
}

enum BoundedRecord { Eof, Line { bytes_consumed: u64, ended_with_nl: bool }, TooLong { bytes_consumed: u64 } }

fn read_bounded_record<R: BufRead>(reader: &mut R, buf: &mut Vec<u8>, max_bytes: usize) -> std::io::Result<BoundedRecord> {
    buf.clear();
    let n = reader.by_ref().take((max_bytes as u64).saturating_add(1)).read_until(b'\n', buf)?;
    if n == 0 { return Ok(BoundedRecord::Eof); }
    let ended_with_nl = buf.ends_with(b"\n");
    if buf.len() <= max_bytes { return Ok(BoundedRecord::Line { bytes_consumed: n as u64, ended_with_nl }); }
    let mut consumed = n as u64;
    buf.clear();
    if !ended_with_nl {
        loop {
            let available = reader.fill_buf()?;
            if available.is_empty() { break; }
            if let Some(pos) = available.iter().position(|&b| b == b'\n') {
                reader.consume(pos + 1);
                consumed = consumed.saturating_add((pos + 1) as u64);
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
    #[cfg(unix)] { use std::os::unix::fs::OpenOptionsExt; opts.mode(0o600); }
    let _ = opts.open(path).with_context(|| format!("create private file {}", path.display()))?;
    Ok(())
}

#[cfg(unix)]
fn file_inode(meta: &fs::Metadata) -> u64 { use std::os::unix::fs::MetadataExt; meta.ino() }
#[cfg(not(unix))]
fn file_inode(_meta: &fs::Metadata) -> u64 { 0 }

fn is_safe_id(id: &str) -> bool { !id.is_empty() && !id.contains('/') && !id.contains('\\') && !id.contains("..") }

fn read_chat_title_no_unpack(store: &SessionStore, pid: &str, cid: &str) -> Option<String> {
    if !is_safe_id(pid) || !is_safe_id(cid) { return None; }
    let meta_path = store.conversation_meta_path(pid, cid);
    if meta_path.is_file() {
        let mut raw = String::new();
        File::open(&meta_path).ok()?.take(MAX_META_READ_BYTES).read_to_string(&mut raw).ok()?;
        let t = serde_json::from_str::<ConversationMeta>(&raw).ok()?.title;
        return (!t.trim().is_empty()).then(|| t.trim().to_string());
    }
    let arc_path = conversation_archive_path(store, pid, cid);
    if arc_path.is_file() && let Ok(meta) = read_archived_conversation_meta(&arc_path) {
        let t = meta.title.trim();
        return (!t.is_empty()).then(|| t.to_string());
    }
    None
}

fn resolve_chat_title(store: Option<&SessionStore>, cache: &mut HashMap<(String, String), String>, pid: &str, cid: &str) -> String {
    let Some(s) = store else { return String::new(); };
    if pid.is_empty() || cid.is_empty() { return String::new(); }
    let key = (pid.to_string(), cid.to_string());
    if let Some(cached) = cache.get(&key) { return cached.clone(); }
    let found = read_chat_title_no_unpack(s, pid, cid).unwrap_or_default();
    cache.insert(key, found.clone());
    found
}

fn refresh_blank_chat_titles(tx: &rusqlite::Transaction<'_>, store: &SessionStore, cache: &mut HashMap<(String, String), String>) -> Result<()> {
    let pending: Vec<(String, String)> = {
        let mut stmt = tx.prepare_cached("SELECT conversation_id, project_id FROM chat_usage WHERE project_id != '' AND (title = '' OR title = 'New Conversation')")?;
        let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?;
        rows.collect::<rusqlite::Result<Vec<_>>>()?
    };
    if pending.is_empty() { return Ok(()); }
    let mut update = tx.prepare_cached("UPDATE chat_usage SET title = ?1 WHERE conversation_id = ?2")?;
    for (cid, pid) in pending {
        let resolved = resolve_chat_title(Some(store), cache, &pid, &cid);
        if !resolved.is_empty() && resolved != "New Conversation" { update.execute(params![&resolved, &cid])?; }
    }
    Ok(())
}

fn normalize_role(raw: &str) -> String {
    let lower = raw.trim().to_ascii_lowercase();
    if lower.is_empty() { return "other".into(); }
    if lower.starts_with("web_research") { return "research".into(); }
    for base in ["specifier", "hardener", "executor", "research", "enhancer"] {
        if lower == base || lower.strip_prefix(base).is_some_and(|r| r.starts_with('-') || r.starts_with('_')) { return base.into(); }
    }
    lower
}

fn compute_cache_hit_pct(cached_tokens: u64, input_tokens: u64) -> f64 {
    if input_tokens == 0 { 0.0 } else { ((cached_tokens as f64 / input_tokens as f64) * 100.0).clamp(0.0, 100.0) }
}

/// Estimates USD saved by prompt caching assuming cached input tokens are billed at ~10%
/// of the uncached input rate (90% discount), using the observed average cost per billable unit.
fn estimate_cache_savings_usd(input_tokens: u64, cached_tokens: u64, output_tokens: u64, cost_usd: f64) -> f64 {
    if !cost_usd.is_finite() || cost_usd <= 0.0 || cached_tokens == 0 { return 0.0; }
    let effective_cached = cached_tokens.min(input_tokens);
    if effective_cached == 0 { return 0.0; }
    let c = effective_cached as f64;
    let billable = input_tokens.saturating_sub(effective_cached) as f64 + 0.1 * c + output_tokens as f64;
    if billable <= 0.0 || !billable.is_finite() { return 0.0; }
    let saved = 0.9 * c * (cost_usd / billable);
    if saved.is_finite() && saved > 0.0 { saved } else { 0.0 }
}

fn sanitize_cost(v: f64) -> f64 { if v.is_finite() && v >= 0.0 { v } else { 0.0 } }
fn nonneg_u64(v: i64) -> u64 { v.max(0) as u64 }
pub(crate) fn format_date(d: Date) -> String { format!("{:04}-{:02}-{:02}", d.year(), d.month(), d.day()) }
fn shift_date(base: Date, delta_days: i64) -> Date { base.checked_add(Span::new().days(delta_days)).unwrap_or(base) }
pub fn local_today(tz_offset_secs: Option<i32>) -> Date { ts_ms_to_date(now_unix_ms(), tz_offset_secs) }

pub fn ts_ms_to_date(ts_ms: u64, tz_offset_secs: Option<i32>) -> Date {
    if let Some(off_secs) = tz_offset_secs {
        return ts_ms_to_date_with_offset(ts_ms, Offset::from_seconds(off_secs.clamp(-86_399, 86_399)).unwrap_or(Offset::UTC));
    }
    #[cfg(unix)]
    if let Some(d) = unix_local_date(ts_ms) { return d; }
    ts_ms_to_date_with_offset(ts_ms, Offset::UTC)
}

fn ts_ms_to_date_with_offset(ts_ms: u64, offset: Offset) -> Date {
    Timestamp::from_millisecond(ts_ms.min(i64::MAX as u64) as i64)
        .map(|ts| offset.to_datetime(ts).date()).unwrap_or_else(|_| jiff::civil::date(1970, 1, 1))
}

#[cfg(unix)]
fn unix_local_date(ts_ms: u64) -> Option<Date> {
    let secs = (ts_ms / 1000) as libc::time_t;
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    if unsafe { libc::localtime_r(&secs, &mut tm) }.is_null() { return None; }
    Date::new(i16::try_from(tm.tm_year.checked_add(1900)?).ok()?, i8::try_from(tm.tm_mon.checked_add(1)?).ok()?, i8::try_from(tm.tm_mday).ok()?).ok()
}
