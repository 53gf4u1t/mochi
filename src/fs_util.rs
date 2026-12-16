use anyhow::{Context, Result};
use flate2::read::GzDecoder;
use reqwest::Client;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::OnceLock;
use std::time::Duration;
use tempfile::NamedTempFile;
use walkdir::WalkDir;

static SHARED_HTTP: OnceLock<Client> = OnceLock::new();
static SHARED_UREQ: OnceLock<ureq::Agent> = OnceLock::new();

/// Shared process-wide `reqwest::Client` reusing one TLS root store, DNS resolver, and HTTP/2 pool.
pub fn shared_http() -> &'static Client {
    SHARED_HTTP.get_or_init(|| {
        Client::builder()
            .connect_timeout(Duration::from_secs(20))
            .timeout(Duration::from_secs(120))
            .user_agent("mochi/0.1.0")
            .build()
            .unwrap_or_default()
    })
}

/// Shared blocking `ureq::Agent` for synchronous downloads & local daemon RPC (no Tokio runtime mismatch).
pub fn shared_blocking_http() -> &'static ureq::Agent {
    SHARED_UREQ.get_or_init(|| {
        ureq::Agent::config_builder()
            .timeout_connect(Some(Duration::from_secs(20)))
            .timeout_recv_body(Some(Duration::from_secs(300)))
            .user_agent("mochi/0.1.0")
            .build()
            .into()
    })
}

/// Atomically writes `bytes` to `path` via `tempfile::NamedTempFile` + `sync_all` + atomic rename.
pub fn atomic_write(path: impl AsRef<Path>, bytes: impl AsRef<[u8]>) -> Result<()> {
    write_atomic_inner(path.as_ref(), bytes.as_ref(), false)
}

/// Atomically writes `bytes` to `path` with `0600` permissions from creation (zero world-readable window).
pub fn atomic_write_private(path: impl AsRef<Path>, bytes: impl AsRef<[u8]>) -> Result<()> {
    write_atomic_inner(path.as_ref(), bytes.as_ref(), true)
}

fn write_atomic_inner(path: &Path, bytes: &[u8], private: bool) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).with_context(|| format!("create dir {}", parent.display()))?;
    // `NamedTempFile::new_in` creates temp files atomically with `0600` mode (O_CREAT|O_EXCL) on Unix.
    let mut tmp = NamedTempFile::new_in(parent)
        .with_context(|| format!("create temp in {}", parent.display()))?;
    #[cfg(unix)]
    if !private {
        use std::os::unix::fs::PermissionsExt;
        let _ = tmp
            .as_file()
            .set_permissions(fs::Permissions::from_mode(0o644));
    }
    let _ = private;
    tmp.write_all(bytes)
        .with_context(|| format!("write temp for {}", path.display()))?;
    tmp.as_file()
        .sync_all()
        .with_context(|| format!("fsync temp for {}", path.display()))?;
    tmp.persist(path)
        .map_err(|e| anyhow::anyhow!("commit {}: {}", path.display(), e.error))?;
    Ok(())
}

/// Synchronously streams a URL into `dest` via `ureq` + atomic `NamedTempFile` (safe for multi-GB downloads).
pub fn download_to_file_sync(url: &str, dest: &Path, bearer: Option<&str>) -> Result<()> {
    let t0 = std::time::Instant::now();
    let target = dest
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| dest.display().to_string());
    let parent = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).with_context(|| format!("create dir {}", parent.display()))?;
    let mut req = shared_blocking_http().get(url);
    if let Some(tok) = bearer {
        req = req.header("Authorization", &format!("Bearer {tok}"));
    }
    let resp = match req.call() {
        Ok(r) => r,
        Err(e) => {
            crate::system_log::emit(
                None,
                None,
                crate::system_log::SystemEventKind::DownloadEvent {
                    target,
                    url: url.into(),
                    status: "error".into(),
                    bytes: 0,
                    duration_ms: t0.elapsed().as_millis() as u64,
                    detail: e.to_string(),
                },
            );
            return Err(anyhow::Error::new(e).context(format!("fetch {url}")));
        }
    };
    let mut tmp = NamedTempFile::new_in(parent)
        .with_context(|| format!("create part file in {}", parent.display()))?;
    let mut reader = resp.into_body().into_reader();
    let bytes = std::io::copy(&mut reader, &mut tmp)
        .with_context(|| format!("stream {url} to {}", dest.display()))?;
    tmp.as_file().sync_all()?;
    tmp.persist(dest)
        .map_err(|e| anyhow::anyhow!("commit {}: {}", dest.display(), e.error))?;
    crate::system_log::emit(
        None,
        None,
        crate::system_log::SystemEventKind::DownloadEvent {
            target,
            url: url.into(),
            status: "ok".into(),
            bytes,
            duration_ms: t0.elapsed().as_millis() as u64,
            detail: dest.display().to_string(),
        },
    );
    Ok(())
}

/// Safely extracts a `.tar.gz` archive into `dst_dir` with strict path-traversal protection,
/// a cumulative byte cap (`max_bytes`), relative sibling-only symlinks, and an entry path filter.
pub fn extract_tgz_safely(
    tgz_path: &Path,
    dst_dir: &Path,
    max_bytes: u64,
    keep_file: impl Fn(&Path) -> bool,
) -> Result<()> {
    let file = File::open(tgz_path).with_context(|| format!("open {}", tgz_path.display()))?;
    let mut ar = tar::Archive::new(GzDecoder::new(file));
    let mut total_bytes = 0u64;
    for entry in ar.entries().context("read tar.gz entries")? {
        let mut ent = entry?;
        let raw_path = ent.path()?;
        let mut clean = PathBuf::new();
        for c in raw_path.components() {
            match c {
                Component::CurDir => {}
                Component::Normal(p) => clean.push(p),
                _ => anyhow::bail!("unsafe path in archive: {}", raw_path.display()),
            }
        }
        if clean.as_os_str().is_empty() {
            continue;
        }
        let kind = ent.header().entry_type();
        let dest = dst_dir.join(&clean);
        if kind.is_dir() {
            continue;
        } else if kind.is_file() {
            if !keep_file(&clean) {
                continue;
            }
            total_bytes = total_bytes.saturating_add(ent.size());
            if total_bytes > max_bytes {
                anyhow::bail!("archive exceeded {max_bytes} byte extraction limit");
            }
            if let Some(p) = dest.parent() {
                fs::create_dir_all(p)?;
            }
            ent.unpack(&dest)?;
        } else if kind.is_symlink() {
            if !keep_file(&clean) {
                continue;
            }
            if let Ok(Some(link)) = ent.link_name() {
                let link_s = link.to_string_lossy();
                if !link.is_absolute()
                    && !link_s.contains("..")
                    && !link_s.contains('/')
                    && !link_s.contains('\\')
                {
                    if let Some(p) = dest.parent() {
                        fs::create_dir_all(p)?;
                    }
                    let _ = fs::remove_file(&dest);
                    #[cfg(unix)]
                    let _ = std::os::unix::fs::symlink(&link, &dest);
                }
            }
        }
    }
    Ok(())
}

/// Recursively computes total regular-file bytes under `dir` without following symlinks.
pub fn dir_size_bytes(dir: &Path) -> u64 {
    WalkDir::new(dir)
        .follow_links(false)
        .into_iter()
        .flatten()
        .filter(|e| e.file_type().is_file())
        .map(|e| e.metadata().map(|m| m.len()).unwrap_or(0))
        .sum()
}

/// Fallback plain-text extractor using `dom_query` (HTML5 parser) + `html-escape` entity decoder.
pub fn strip_html_fallback(html: &str) -> String {
    let doc = dom_query::Document::from(html);
    doc.select("script, style, noscript, svg, template")
        .remove();
    let raw = doc.text().to_string();
    html_escape::decode_html_entities(&raw).into_owned()
}

pub fn now_unix_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn now_unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

pub fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut chars = s.chars();
    let head: String = chars.by_ref().take(max_chars.saturating_sub(1)).collect();
    if chars.next().is_some() {
        format!("{head}…")
    } else {
        s.to_string()
    }
}
