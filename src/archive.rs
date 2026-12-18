use crate::{fs_util::{FileLock, dir_size_bytes, lock_file, now_unix_secs, safe_rel_path}, session::{ConversationMeta, SessionStore, now_unix_ms, write_json_atomic}};
use anyhow::{Context, Result, anyhow};
use std::{fs::{self, File}, io::Read, path::{Path, PathBuf}, time::{Duration, UNIX_EPOCH}};
use walkdir::WalkDir;

pub const DEFAULT_COLD_AGE_SECS: u64 = 7 * 24 * 60 * 60;
pub const ZSTD_ARCHIVE_LEVEL: i32 = 6;
pub const ARCHIVE_SUFFIX: &str = ".tar.zst";
const MAX_ARCHIVE_UNPACK_BYTES: u64 = 512 * 1024 * 1024;
const MAX_ARCHIVE_ENTRIES: usize = 50_000;
const MAX_META_JSON_BYTES: u64 = 2 * 1024 * 1024;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ArchiveStats { pub bytes_before: u64, pub bytes_after: u64 }
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SweepReport { pub archived: usize, pub skipped_active: usize, pub skipped_recent: usize, pub bytes_before: u64, pub bytes_after: u64 }

fn lock_conversation(conv_dir: &Path) -> Result<FileLock> {
    let parent = conv_dir.parent().ok_or_else(|| anyhow!("invalid conversation dir"))?;
    lock_file(&parent.join(format!(".{}.archive.lock", conv_dir.file_name().and_then(|s| s.to_str()).unwrap_or("conv"))))
}
fn open_tar_zst(path: &Path) -> Result<tar::Archive<impl Read>> {
    Ok(tar::Archive::new(zstd::stream::Decoder::new(File::open(path).with_context(|| format!("open archive {}", path.display()))?).context("init zstd decoder")?))
}
pub fn conversation_archive_path(store: &SessionStore, pid: &str, cid: &str) -> PathBuf { store.conversations_dir(pid).join(format!("{cid}{ARCHIVE_SUFFIX}")) }
pub fn is_conversation_archived(store: &SessionStore, pid: &str, cid: &str) -> bool { !store.conversation_dir(pid, cid).exists() && conversation_archive_path(store, pid, cid).is_file() }

pub fn archive_conversation_dir(conv_dir: &Path, archive_path: &Path, level: i32) -> Result<ArchiveStats> {
    let (t0, _lock) = (std::time::Instant::now(), lock_conversation(conv_dir)?);
    if !conv_dir.is_dir() { anyhow::bail!("conversation directory does not exist: {}", conv_dir.display()); }
    let _ = fs::remove_dir_all(crate::tool_output::tool_outputs_dir(conv_dir));
    let bytes_before = dir_size_bytes(conv_dir);
    if let Some(parent) = archive_path.parent() { fs::create_dir_all(parent)?; }
    let tmp = archive_path.with_extension(format!("zst.tmp.{}", std::process::id()));
    let write_res = (|| -> Result<()> {
        let mut enc = zstd::stream::Encoder::new(File::create(&tmp).with_context(|| format!("create temp archive {}", tmp.display()))?, level).context("init zstd encoder")?;
        { let mut tar = tar::Builder::new(&mut enc); tar.follow_symlinks(false); tar.append_dir_all(".", conv_dir).with_context(|| format!("tar {}", conv_dir.display()))?; tar.finish().context("finish tar stream")?; }
        enc.finish().context("finish zstd stream")?.sync_all().context("sync archive to disk")
    })();
    if let Err(e) = write_res { let _ = fs::remove_file(&tmp); return Err(e); }
    if let Err(e) = verify_archive(&tmp) { let _ = fs::remove_file(&tmp); return Err(e.context("archive integrity verification failed")); }
    fs::rename(&tmp, archive_path).with_context(|| format!("commit archive {}", archive_path.display()))?;
    let bytes_after = fs::metadata(archive_path).map(|m| m.len()).unwrap_or(0);
    fs::remove_dir_all(conv_dir).with_context(|| format!("remove archived source dir {}", conv_dir.display()))?;
    crate::system_log::emit(None, None, crate::system_log::SystemEventKind::ArchiveEvent { action: "archive".into(), target: archive_path.display().to_string(), bytes: bytes_after, duration_ms: t0.elapsed().as_millis() as u64, ok: true });
    Ok(ArchiveStats { bytes_before, bytes_after })
}
fn verify_archive(archive_path: &Path) -> Result<()> {
    let mut saw_any = false;
    for entry in open_tar_zst(archive_path)?.entries()? { safe_rel_path(&entry?.path()?)?; saw_any = true; }
    if !saw_any { anyhow::bail!("archive contains zero entries"); }
    Ok(())
}
pub fn read_archived_conversation_meta(archive_path: &Path) -> Result<ConversationMeta> {
    for entry in open_tar_zst(archive_path)?.entries()? {
        let ent = entry?; let p = ent.path()?;
        if p.file_name().and_then(|s| s.to_str()) == Some("conversation.json") && p.components().count() <= 2 {
            let mut raw = String::new(); ent.take(MAX_META_JSON_BYTES).read_to_string(&mut raw)?;
            return serde_json::from_str(&raw).context("parse archived conversation.json");
        }
    }
    Err(anyhow!("conversation.json missing in archive {}", archive_path.display()))
}

pub fn unpack_conversation_archive(archive_path: &Path, conv_dir: &Path) -> Result<()> {
    let _lock = lock_conversation(conv_dir)?;
    if !archive_path.is_file() { anyhow::bail!("archive not found: {}", archive_path.display()); }
    let parent = conv_dir.parent().ok_or_else(|| anyhow!("invalid conversation dir"))?;
    let tmp_dir = parent.join(format!(".unpack-{}-{}", std::process::id(), now_unix_ms()));
    fs::create_dir_all(&tmp_dir)?;
    let unpack_res = (|| -> Result<()> {
        let (mut total_bytes, mut entries) = (0u64, 0usize);
        for entry in open_tar_zst(archive_path)?.entries()? {
            entries += 1; if entries > MAX_ARCHIVE_ENTRIES { anyhow::bail!("archive exceeded max entry count ({MAX_ARCHIVE_ENTRIES})"); }
            let mut ent = entry?; let (rel, kind) = (safe_rel_path(&ent.path()?)?, ent.header().entry_type());
            if kind.is_symlink() || kind.is_hard_link() { anyhow::bail!("refusing unsafe link entry in archive: {}", rel.display()); }
            total_bytes = total_bytes.saturating_add(ent.size());
            if total_bytes > MAX_ARCHIVE_UNPACK_BYTES { anyhow::bail!("archive exceeded max decompressed size ({MAX_ARCHIVE_UNPACK_BYTES} bytes)"); }
            let dest = tmp_dir.join(&rel);
            if kind.is_dir() { fs::create_dir_all(&dest)?; } else { if let Some(p) = dest.parent() { fs::create_dir_all(p)?; } ent.unpack(&dest)?; }
        }
        Ok(())
    })();
    if let Err(e) = unpack_res { let _ = fs::remove_dir_all(&tmp_dir); return Err(e); }
    let (backup_dir, had_old) = (parent.join(format!(".backup-{}-{}", std::process::id(), now_unix_ms())), conv_dir.exists());
    if had_old { fs::rename(conv_dir, &backup_dir).with_context(|| format!("backup existing {}", conv_dir.display()))?; }
    if let Err(e) = fs::rename(&tmp_dir, conv_dir) {
        let _ = fs::remove_dir_all(&tmp_dir); if had_old { let _ = fs::rename(&backup_dir, conv_dir); }
        return Err(e).with_context(|| format!("commit unpacked {}", conv_dir.display()));
    }
    if had_old { let _ = fs::remove_dir_all(&backup_dir); }
    fs::remove_file(archive_path).with_context(|| format!("remove unpacked archive {}", archive_path.display()))?;
    let meta_path = conv_dir.join("conversation.json");
    if meta_path.is_file() {
        let raw = fs::read_to_string(&meta_path).with_context(|| format!("read {}", meta_path.display()))?;
        let mut meta: ConversationMeta = serde_json::from_str(&raw).with_context(|| format!("parse {}", meta_path.display()))?;
        meta.updated_at = now_unix_ms();
        write_json_atomic(&meta_path, &meta)?;
    }
    Ok(())
}

pub fn sweep_cold_conversations(data_dir: &Path, active_pid: Option<&str>, active_cid: Option<&str>, max_age_secs: u64, now_secs: Option<u64>) -> Result<SweepReport> {
    let (store, now, mut report) = (SessionStore::new(data_dir.to_path_buf()), now_secs.unwrap_or_else(now_unix_secs), SweepReport::default());
    let projects_root = store.projects_root();
    if !projects_root.is_dir() { return Ok(report); }
    for proj_ent in fs::read_dir(&projects_root)?.flatten() {
        let pid = proj_ent.file_name().to_string_lossy().to_string();
        let convs_dir = store.conversations_dir(&pid);
        if !convs_dir.is_dir() { continue; }
        for conv_ent in fs::read_dir(&convs_dir)?.flatten() {
            let (path, cid) = (conv_ent.path(), conv_ent.file_name().to_string_lossy().to_string());
            if !path.is_dir() || cid.starts_with('.') { continue; }
            if active_pid == Some(pid.as_str()) && active_cid == Some(cid.as_str()) { report.skipped_active += 1; continue; }
            if now.saturating_sub(latest_activity_secs(&path)) < max_age_secs { report.skipped_recent += 1; continue; }
            if let Ok(st) = archive_conversation_dir(&path, &conversation_archive_path(&store, &pid, &cid), ZSTD_ARCHIVE_LEVEL) {
                report.archived += 1; report.bytes_before += st.bytes_before; report.bytes_after += st.bytes_after;
            }
        }
    }
    Ok(report)
}

pub fn spawn_periodic_archive_sweeper(data_dir: PathBuf, active_pid: Option<String>, active_cid: Option<String>) {
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(Duration::from_secs(6 * 3600));
        loop {
            tick.tick().await;
            let (d, p, c) = (data_dir.clone(), active_pid.clone(), active_cid.clone());
            let _ = tokio::task::spawn_blocking(move || {
                let _ = sweep_cold_conversations(&d, p.as_deref(), c.as_deref(), DEFAULT_COLD_AGE_SECS, None);
                let _ = crate::probe_crates::prune_unused_crates(&crate::probe_crates::probe_crates_dir(&d), now_unix_secs(), crate::probe_crates::PROBE_CRATE_PRUNE_SECS);
            }).await;
        }
    });
}
fn latest_activity_secs(conv_dir: &Path) -> u64 {
    let mut latest = WalkDir::new(conv_dir).follow_links(false).into_iter().flatten()
        .filter_map(|e| e.metadata().ok()?.modified().ok()?.duration_since(UNIX_EPOCH).ok().map(|d| d.as_secs())).max().unwrap_or(0);
    if let Ok(raw) = fs::read_to_string(conv_dir.join("conversation.json")) && let Ok(meta) = serde_json::from_str::<ConversationMeta>(&raw) { latest = latest.max(meta.updated_at / 1000); }
    latest
}
