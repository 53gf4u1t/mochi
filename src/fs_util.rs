use anyhow::{Context, Result};
use reqwest::Client;
use std::fs;
use std::path::Path;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
static SHARED_HTTP: OnceLock<Client> = OnceLock::new();

/// Shared process-wide `reqwest::Client` reusing one TLS root store, DNS resolver, and HTTP/2 pool.
pub fn shared_http() -> &'static Client {
    SHARED_HTTP.get_or_init(|| {
        Client::builder()
            .timeout(Duration::from_secs(120))
            .user_agent("mochi/0.1")
            .build()
            .unwrap_or_default()
    })
}

/// Atomically writes `bytes` to `path` using a PID+sequence-unique sibling temp file (race-free).
pub fn atomic_write(path: impl AsRef<Path>, bytes: impl AsRef<[u8]>) -> Result<()> {
    write_atomic_inner(path.as_ref(), bytes.as_ref(), false)
}

/// Atomically writes `bytes` to `path` with `0600` permissions on Unix (for secrets/config).
pub fn atomic_write_private(path: impl AsRef<Path>, bytes: impl AsRef<[u8]>) -> Result<()> {
    write_atomic_inner(path.as_ref(), bytes.as_ref(), true)
}

fn write_atomic_inner(path: &Path, bytes: &[u8], private: bool) -> Result<()> {
    if let Some(parent) = path.parent() { fs::create_dir_all(parent)?; }
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("tmp.{}.{seq}", std::process::id()));
    fs::write(&tmp, bytes).with_context(|| format!("write temp {}", tmp.display()))?;
    #[cfg(unix)]
    if private {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600))?;
    }
    let _ = private;
    fs::rename(&tmp, path).with_context(|| format!("commit {}", path.display()))?;
    Ok(())
}

/// Synchronously streams a URL into `dest` via an atomic temp file (safe from sync or any Tokio runtime).
pub fn download_to_file_sync(url: &str, dest: &Path, bearer: Option<&str>) -> Result<()> {
    if let Some(parent) = dest.parent() { fs::create_dir_all(parent)?; }
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = dest.with_extension(format!("part.{}.{seq}", std::process::id()));
    let (url_s, tmp_c, tok) = (url.to_string(), tmp.clone(), bearer.map(str::to_string));
    let res = std::thread::spawn(move || -> Result<()> {
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
        rt.block_on(async move {
            use std::io::Write;
            let mut req = shared_http().get(&url_s);
            if let Some(t) = tok { req = req.bearer_auth(t); }
            let mut resp = req.send().await.with_context(|| format!("fetch {url_s}"))?.error_for_status()?;
            let mut out = fs::File::create(&tmp_c)?;
            while let Some(chunk) = resp.chunk().await? { out.write_all(&chunk)?; }
            Ok(())
        })
    }).join().map_err(|_| anyhow::anyhow!("download thread panicked"))?;
    if let Err(e) = res { let _ = fs::remove_file(&tmp); return Err(e); }
    fs::rename(&tmp, dest)?;
    Ok(())
}

/// Recursively computes total file size in bytes under `dir`.
pub fn dir_size_bytes(dir: &Path) -> u64 {
    let Ok(entries) = fs::read_dir(dir) else { return 0; };
    entries.flatten().map(|e| {
        let p = e.path();
        if p.is_dir() { dir_size_bytes(&p) } else { e.metadata().map(|m| m.len()).unwrap_or(0) }
    }).sum()
}

/// Minimal fallback plain-text extractor when `dom_smoothie` yields sparse text (replaces `html2text`).
pub fn strip_html_fallback(html: &str) -> String {
    let mut out = String::with_capacity(html.len().min(16_384));
    let bytes = html.as_bytes();
    let (mut i, mut skip_end): (usize, Option<&[u8]>) = (0, None);
    while i < bytes.len() {
        if let Some(end_tag) = skip_end {
            if bytes[i..].len() >= end_tag.len() && bytes[i..i + end_tag.len()].eq_ignore_ascii_case(end_tag) {
                i += end_tag.len(); skip_end = None;
            } else { i += 1; }
            continue;
        }
        if bytes[i] == b'<' {
            let start = i + 1;
            let end = bytes[start..].iter().position(|&b| b == b'>').map(|p| start + p).unwrap_or(bytes.len());
            let tag = html[start..end].trim();
            let lo = tag.split_whitespace().next().unwrap_or("").to_ascii_lowercase();
            if lo == "script" { skip_end = Some(b"</script>"); }
            else if lo == "style" { skip_end = Some(b"</style>"); }
            else if matches!(lo.trim_start_matches('/'), "p" | "div" | "br" | "li" | "tr" | "h1" | "h2" | "h3" | "h4" | "h5" | "h6" | "section" | "article") {
                out.push('\n');
            }
            i = (end + 1).min(bytes.len());
        } else {
            let next_lt = bytes[i..].iter().position(|&b| b == b'<').map(|p| i + p).unwrap_or(bytes.len());
            out.push_str(&html[i..next_lt]);
            i = next_lt;
        }
    }
    out.replace("&nbsp;", " ").replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&#39;", "'")
}
