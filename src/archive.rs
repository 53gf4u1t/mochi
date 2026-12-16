use crate::fs_util::dir_size_bytes;
use crate::session::{ConversationMeta, SessionStore, now_unix_ms, write_json_atomic};
use anyhow::{Context, Result, anyhow};
use std::fs::{self, File, OpenOptions};
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use walkdir::WalkDir;

/// Conversations untouched for more than 7 days are auto-archived to `.tar.zst`.
pub const DEFAULT_COLD_AGE_SECS: u64 = 7 * 24 * 60 * 60;
/// Balanced zstd compression level (6): fast, low RAM (~8 MB window vs >128 MB at level 19), great ratio on JSONL.
pub const ZSTD_ARCHIVE_LEVEL: i32 = 6;
pub const ARCHIVE_SUFFIX: &str = ".tar.zst";
const MAX_ARCHIVE_UNPACK_BYTES: u64 = 512 * 1024 * 1024;
const MAX_ARCHIVE_ENTRIES: usize = 50_000;
const MAX_META_JSON_BYTES: u64 = 2 * 1024 * 1024;

struct ArchiveLockGuard(File);
impl Drop for ArchiveLockGuard { fn drop(&mut self) { let _ = self.0.unlock(); } }
fn lock_conversation(conv_dir: &Path) -> Result<ArchiveLockGuard> {
    let parent = conv_dir.parent().ok_or_else(|| anyhow!("invalid conversation dir"))?;
    fs::create_dir_all(parent)?;
    let name = conv_dir.file_name().and_then(|s| s.to_str()).unwrap_or("conv");
    let lock_path = parent.join(format!(".{name}.archive.lock"));
    let f = OpenOptions::new().create(true).read(true).write(true).truncate(false).open(&lock_path)?;
    f.lock().with_context(|| format!("lock {}", lock_path.display()))?;
    Ok(ArchiveLockGuard(f))
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ArchiveStats { pub bytes_before: u64, pub bytes_after: u64 }

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SweepReport { pub archived: usize, pub skipped_active: usize, pub skipped_recent: usize, pub bytes_before: u64, pub bytes_after: u64 }

pub fn conversation_archive_path(store: &SessionStore, pid: &str, cid: &str) -> PathBuf {
    store.conversations_dir(pid).join(format!("{cid}{ARCHIVE_SUFFIX}"))
}

pub fn is_conversation_archived(store: &SessionStore, pid: &str, cid: &str) -> bool {
    !store.conversation_dir(pid, cid).exists() && conversation_archive_path(store, pid, cid).is_file()
}

/// Compresses `conv_dir` into a verified `.tar.zst` archive atomically, then removes `conv_dir`.
pub fn archive_conversation_dir(conv_dir: &Path, archive_path: &Path, level: i32) -> Result<ArchiveStats> {
    let t0 = std::time::Instant::now();
    let _lock = lock_conversation(conv_dir)?;
    if !conv_dir.is_dir() {
        anyhow::bail!("conversation directory does not exist: {}", conv_dir.display());
    }
    let bytes_before = dir_size_bytes(conv_dir);
    if let Some(parent) = archive_path.parent() { fs::create_dir_all(parent)?; }
    let tmp = archive_path.with_extension(format!("zst.tmp.{}", std::process::id()));

    let write_res = (|| -> Result<()> {
        let out = File::create(&tmp).with_context(|| format!("create temp archive {}", tmp.display()))?;
        let mut enc = zstd::stream::Encoder::new(out, level).context("init zstd encoder")?;
        {
            let mut tar = tar::Builder::new(&mut enc);
            tar.follow_symlinks(false);
            tar.append_dir_all(".", conv_dir).with_context(|| format!("tar {}", conv_dir.display()))?;
            tar.finish().context("finish tar stream")?;
        }
        let file = enc.finish().context("finish zstd stream")?;
        file.sync_all().context("sync archive to disk")?;
        Ok(())
    })();
    if let Err(e) = write_res { let _ = fs::remove_file(&tmp); return Err(e); }
    if let Err(e) = verify_archive(&tmp) { let _ = fs::remove_file(&tmp); return Err(e.context("archive integrity verification failed")); }
    fs::rename(&tmp, archive_path).with_context(|| format!("commit archive {}", archive_path.display()))?;
    let bytes_after = fs::metadata(archive_path).map(|m| m.len()).unwrap_or(0);
    fs::remove_dir_all(conv_dir).with_context(|| format!("remove archived source dir {}", conv_dir.display()))?;
    crate::system_log::emit(
        None,
        None,
        crate::system_log::SystemEventKind::ArchiveEvent {
            action: "archive".into(),
            target: archive_path.display().to_string(),
            bytes: bytes_after,
            duration_ms: t0.elapsed().as_millis() as u64,
            ok: true,
        },
    );
    Ok(ArchiveStats { bytes_before, bytes_after })
}

fn verify_archive(archive_path: &Path) -> Result<()> {
    let mut ar = tar::Archive::new(zstd::stream::Decoder::new(File::open(archive_path)?)?);
    let mut saw_any = false;
    for entry in ar.entries()? { validate_safe_rel_path(&entry?.path()?)?; saw_any = true; }
    if !saw_any { anyhow::bail!("archive contains zero entries"); }
    Ok(())
}

/// Reads `conversation.json` directly from a `.tar.zst` archive without unpacking the folder.
pub fn read_archived_conversation_meta(archive_path: &Path) -> Result<ConversationMeta> {
    let file = File::open(archive_path).with_context(|| format!("open archive {}", archive_path.display()))?;
    let dec = zstd::stream::Decoder::new(file).context("init zstd decoder")?;
    let mut ar = tar::Archive::new(dec);
    for entry in ar.entries()? {
        let ent = entry?;
        let p = ent.path()?;
        if p.file_name().and_then(|s| s.to_str()) == Some("conversation.json") && p.components().count() <= 2 {
            let mut raw = String::new();
            ent.take(MAX_META_JSON_BYTES).read_to_string(&mut raw)?;
            return serde_json::from_str(&raw).context("parse archived conversation.json");
        }
    }
    Err(anyhow!("conversation.json missing in archive {}", archive_path.display()))
}

/// Atomically unpacks `archive_path` into `conv_dir`, validates all paths against traversal,
/// removes the archive, and refreshes `updated_at` so it stays warm.
pub fn unpack_conversation_archive(archive_path: &Path, conv_dir: &Path) -> Result<()> {
    let _lock = lock_conversation(conv_dir)?;
    if !archive_path.is_file() {
        anyhow::bail!("archive not found: {}", archive_path.display());
    }
    let parent = conv_dir.parent().ok_or_else(|| anyhow!("invalid conversation dir"))?;
    fs::create_dir_all(parent)?;
    let tmp_dir = parent.join(format!(".unpack-{}-{}", std::process::id(), now_unix_ms()));
    fs::create_dir_all(&tmp_dir)?;

    let unpack_res = (|| -> Result<()> {
        let file = File::open(archive_path)?;
        let dec = zstd::stream::Decoder::new(file)?;
        let mut ar = tar::Archive::new(dec);
        let (mut total_bytes, mut entries) = (0u64, 0usize);
        for entry in ar.entries()? {
            entries += 1;
            if entries > MAX_ARCHIVE_ENTRIES {
                anyhow::bail!("archive exceeded max entry count ({MAX_ARCHIVE_ENTRIES})");
            }
            let mut ent = entry?;
            let rel = validate_safe_rel_path(&ent.path()?)?;
            if ent.header().entry_type().is_symlink() || ent.header().entry_type().is_hard_link() {
                anyhow::bail!("refusing unsafe link entry in archive: {}", rel.display());
            }
            total_bytes = total_bytes.saturating_add(ent.size());
            if total_bytes > MAX_ARCHIVE_UNPACK_BYTES {
                anyhow::bail!("archive exceeded max decompressed size ({MAX_ARCHIVE_UNPACK_BYTES} bytes)");
            }
            let dest = tmp_dir.join(&rel);
            if ent.header().entry_type().is_dir() {
                fs::create_dir_all(&dest)?;
            } else {
                if let Some(p) = dest.parent() { fs::create_dir_all(p)?; }
                ent.unpack(&dest)?;
            }
        }
        Ok(())
    })();
    if let Err(e) = unpack_res {
        let _ = fs::remove_dir_all(&tmp_dir);
        return Err(e);
    }

    // Atomic directory swap via backup rename so a failed rename never destroys existing conversation data.
    let backup_dir = parent.join(format!(".backup-{}-{}", std::process::id(), now_unix_ms()));
    let had_old = conv_dir.exists();
    if had_old {
        fs::rename(conv_dir, &backup_dir).with_context(|| format!("backup existing {}", conv_dir.display()))?;
    }
    if let Err(e) = fs::rename(&tmp_dir, conv_dir) {
        let _ = fs::remove_dir_all(&tmp_dir);
        if had_old { let _ = fs::rename(&backup_dir, conv_dir); }
        return Err(e).with_context(|| format!("commit unpacked {}", conv_dir.display()));
    }
    if had_old { let _ = fs::remove_dir_all(&backup_dir); }
    let _ = fs::remove_file(archive_path);
    let meta_path = conv_dir.join("conversation.json");
    if meta_path.is_file() && let Ok(raw) = fs::read_to_string(&meta_path) && let Ok(mut meta) = serde_json::from_str::<ConversationMeta>(&raw) {
        meta.updated_at = now_unix_ms();
        let _ = write_json_atomic(&meta_path, &meta);
    }
    Ok(())
}

/// Scans all projects under `data_dir/projects/` and compresses conversations untouched for
/// `> max_age_secs` into `.tar.zst`, never touching `(active_pid, active_cid)`.
pub fn sweep_cold_conversations(
    data_dir: &Path,
    active_pid: Option<&str>,
    active_cid: Option<&str>,
    max_age_secs: u64,
    now_secs: Option<u64>,
) -> Result<SweepReport> {
    let store = SessionStore::new(data_dir.to_path_buf());
    let now = now_secs.unwrap_or_else(|| SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0));
    let mut report = SweepReport::default();
    let projects_root = store.projects_root();
    if !projects_root.is_dir() { return Ok(report); }

    for proj_ent in fs::read_dir(&projects_root)?.flatten() {
        let pid = proj_ent.file_name().to_string_lossy().to_string();
        let convs_dir = store.conversations_dir(&pid);
        if !convs_dir.is_dir() { continue; }
        for conv_ent in fs::read_dir(&convs_dir)?.flatten() {
            let path = conv_ent.path();
            if !path.is_dir() { continue; }
            let cid = conv_ent.file_name().to_string_lossy().to_string();
            if cid.starts_with('.') { continue; }
            if active_pid == Some(pid.as_str()) && active_cid == Some(cid.as_str()) {
                report.skipped_active += 1;
                continue;
            }
            let last_touch = latest_activity_secs(&path);
            if now.saturating_sub(last_touch) < max_age_secs {
                report.skipped_recent += 1;
                continue;
            }
            let dst = conversation_archive_path(&store, &pid, &cid);
            if let Ok(st) = archive_conversation_dir(&path, &dst, ZSTD_ARCHIVE_LEVEL) {
                report.archived += 1;
                report.bytes_before += st.bytes_before;
                report.bytes_after += st.bytes_after;
            }
        }
    }
    Ok(report)
}

/// Spawns a non-blocking background sweeper that runs once at startup and every 6 hours thereafter.
pub fn spawn_periodic_archive_sweeper(data_dir: PathBuf, active_pid: Option<String>, active_cid: Option<String>) {
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(Duration::from_secs(6 * 3600));
        loop {
            tick.tick().await;
            let (d, p, c) = (data_dir.clone(), active_pid.clone(), active_cid.clone());
            let _ = tokio::task::spawn_blocking(move || {
                let _ = sweep_cold_conversations(&d, p.as_deref(), c.as_deref(), DEFAULT_COLD_AGE_SECS, None);
                let now = now_unix_ms() / 1000;
                let _ = crate::probe_crates::prune_unused_crates(
                    &crate::probe_crates::probe_crates_dir(&d), now, crate::probe_crates::PROBE_CRATE_PRUNE_SECS,
                );
            }).await;
        }
    });
}

fn validate_safe_rel_path(path: &Path) -> Result<PathBuf> {
    let mut clean = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(part) => clean.push(part),
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                anyhow::bail!("unsafe path component in archive: {}", path.display());
            }
        }
    }
    Ok(clean)
}

fn latest_activity_secs(conv_dir: &Path) -> u64 {
    let mut latest = newest_mtime_secs(conv_dir);
    let meta_path = conv_dir.join("conversation.json");
    if let Ok(raw) = fs::read_to_string(&meta_path) && let Ok(meta) = serde_json::from_str::<ConversationMeta>(&raw) {
        latest = latest.max(meta.updated_at / 1000);
    }
    latest
}

fn newest_mtime_secs(dir: &Path) -> u64 {
    let mut best = 0u64;
    for ent in WalkDir::new(dir).follow_links(false).into_iter().flatten() {
        if let Ok(m) = ent.metadata()
            && let Ok(t) = m.modified()
            && let Ok(d) = t.duration_since(UNIX_EPOCH)
        {
            best = best.max(d.as_secs());
        }
    }
    best
}
