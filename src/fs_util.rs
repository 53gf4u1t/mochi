use anyhow::{Context, Result};
use flate2::read::GzDecoder;
use reqwest::{Client, ClientBuilder};
use std::{fs::{self, File, OpenOptions}, io::{Read, Write}, path::{Component, Path, PathBuf}, sync::{Arc, OnceLock}, time::{Duration, Instant, SystemTime, UNIX_EPOCH}};
use tempfile::NamedTempFile;
use walkdir::WalkDir;

static SHARED_HTTP: OnceLock<Client> = OnceLock::new();
static SHARED_UREQ: OnceLock<ureq::Agent> = OnceLock::new();

fn webpki_rustls_client_config() -> rustls::ClientConfig {
    let provider = rustls::crypto::CryptoProvider::get_default()
        .cloned()
        .unwrap_or_else(|| Arc::new(rustls::crypto::aws_lc_rs::default_provider()));
    let roots = rustls::RootCertStore::from_iter(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    let mut tls = rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .expect("safe default TLS versions")
        .with_root_certificates(roots)
        .with_no_client_auth();
    tls.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
    tls
}

/// Builds a `reqwest::Client` using OS platform CA certs first, falling back to bundled Mozilla
/// `webpki-roots` when running inside minimal containers that ship without `/etc/ssl/certs`.
pub fn build_http_client(configure: impl Fn(ClientBuilder) -> ClientBuilder) -> Result<Client> {
    let with_defaults = |b: ClientBuilder| {
        configure(
            b.tcp_keepalive(Duration::from_secs(30))
                .http2_keep_alive_interval(Some(Duration::from_secs(30)))
                .http2_keep_alive_while_idle(true),
        )
    };
    match with_defaults(Client::builder()).build() {
        Ok(c) => Ok(c),
        Err(native_err) => with_defaults(Client::builder().tls_backend_preconfigured(webpki_rustls_client_config()))
            .build()
            .with_context(|| format!("initialize TLS HTTP client (system certs failed: {native_err})")),
    }
}

pub fn shared_http() -> &'static Client {
    SHARED_HTTP.get_or_init(|| {
        build_http_client(|b| {
            b.connect_timeout(Duration::from_secs(20))
                .read_timeout(Duration::from_secs(120))
                .user_agent("mochi/0.1.0")
        })
        .expect("initialize TLS HTTP client")
    })
}
pub fn shared_blocking_http() -> &'static ureq::Agent {
    SHARED_UREQ.get_or_init(|| ureq::Agent::config_builder().timeout_connect(Some(Duration::from_secs(20))).timeout_recv_body(Some(Duration::from_secs(300))).user_agent("mochi/0.1.0").build().into())
}

pub(crate) struct FileLock(File);
impl Drop for FileLock { fn drop(&mut self) { let _ = self.0.unlock(); } }
pub(crate) fn lock_file(path: &Path) -> Result<FileLock> {
    if let Some(p) = path.parent().filter(|p| !p.as_os_str().is_empty()) { fs::create_dir_all(p)?; }
    let f = OpenOptions::new().create(true).read(true).write(true).truncate(false).open(path)?;
    f.lock().with_context(|| format!("lock {}", path.display()))?;
    Ok(FileLock(f))
}
pub(crate) fn load_json_or_default<T: Default + serde::de::DeserializeOwned>(path: &Path) -> T {
    fs::read_to_string(path).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default()
}
pub(crate) fn save_json_atomic<T: serde::Serialize>(path: &Path, val: &T) -> Result<()> { atomic_write(path, serde_json::to_string_pretty(val)?) }
pub(crate) fn safe_rel_path(path: &Path) -> Result<PathBuf> {
    let mut clean = PathBuf::new();
    for c in path.components() { match c { Component::CurDir => {} Component::Normal(p) => clean.push(p), _ => anyhow::bail!("unsafe path in archive: {}", path.display()) } }
    Ok(clean)
}

pub fn atomic_write(path: impl AsRef<Path>, bytes: impl AsRef<[u8]>) -> Result<()> { write_atomic_inner(path.as_ref(), bytes.as_ref(), false) }
pub fn atomic_write_private(path: impl AsRef<Path>, bytes: impl AsRef<[u8]>) -> Result<()> { write_atomic_inner(path.as_ref(), bytes.as_ref(), true) }

fn write_atomic_inner(path: &Path, bytes: &[u8], private: bool) -> Result<()> {
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).with_context(|| format!("create dir {}", parent.display()))?;
    let mut tmp = NamedTempFile::new_in(parent).with_context(|| format!("create temp in {}", parent.display()))?; // 0600 on Unix
    #[cfg(unix)]
    if !private { use std::os::unix::fs::PermissionsExt; let _ = tmp.as_file().set_permissions(fs::Permissions::from_mode(0o644)); }
    let _ = private;
    tmp.write_all(bytes).with_context(|| format!("write temp for {}", path.display()))?;
    tmp.as_file().sync_all().with_context(|| format!("fsync temp for {}", path.display()))?;
    tmp.persist(path).map_err(|e| anyhow::anyhow!("commit {}: {}", path.display(), e.error))?; Ok(())
}

fn emit_download(target: String, url: &str, status: &str, bytes: u64, t0: Instant, detail: String) {
    crate::system_log::emit(None, None, crate::system_log::SystemEventKind::DownloadEvent { target, url: url.into(), status: status.into(), bytes, duration_ms: t0.elapsed().as_millis() as u64, detail });
}

pub fn download_to_file_sync(url: &str, dest: &Path, bearer: Option<&str>, max_bytes: u64) -> Result<()> {
    let t0 = Instant::now();
    let target = dest.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| dest.display().to_string());
    let parent = dest.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).with_context(|| format!("create dir {}", parent.display()))?;
    let mut req = shared_blocking_http().get(url);
    if let Some(tok) = bearer { req = req.header("Authorization", &format!("Bearer {tok}")); }
    let resp = match req.call() {
        Ok(r) => r,
        Err(e) => { emit_download(target, url, "error", 0, t0, e.to_string()); return Err(anyhow::Error::new(e).context(format!("fetch {url}"))); }
    };
    let mut tmp = NamedTempFile::new_in(parent).with_context(|| format!("create part file in {}", parent.display()))?;
    let mut reader = resp.into_body().into_reader().take(max_bytes.saturating_add(1));
    let bytes = std::io::copy(&mut reader, &mut tmp).with_context(|| format!("stream {url} to {}", dest.display()))?;
    if bytes > max_bytes {
        emit_download(target, url, "error", bytes, t0, format!("exceeded {max_bytes} byte limit"));
        anyhow::bail!("download {url} exceeded {max_bytes} byte limit");
    }
    tmp.as_file().sync_all()?; tmp.persist(dest).map_err(|e| anyhow::anyhow!("commit {}: {}", dest.display(), e.error))?;
    emit_download(target, url, "ok", bytes, t0, dest.display().to_string()); Ok(())
}

pub fn extract_tgz_safely(tgz_path: &Path, dst_dir: &Path, max_bytes: u64, keep_file: impl Fn(&Path) -> bool) -> Result<()> {
    let mut ar = tar::Archive::new(GzDecoder::new(File::open(tgz_path).with_context(|| format!("open {}", tgz_path.display()))?));
    let mut total_bytes = 0u64;
    for entry in ar.entries().context("read tar.gz entries")? {
        let mut ent = entry?;
        let (clean, kind) = (safe_rel_path(&ent.path()?)?, ent.header().entry_type());
        if clean.as_os_str().is_empty() || kind.is_dir() || (!kind.is_file() && !kind.is_symlink()) || !keep_file(&clean) { continue; }
        let dest = dst_dir.join(&clean);
        if kind.is_file() {
            total_bytes = total_bytes.saturating_add(ent.size());
            if total_bytes > max_bytes { anyhow::bail!("archive exceeded {max_bytes} byte extraction limit"); }
            if let Some(p) = dest.parent() { fs::create_dir_all(p)?; }
            ent.unpack(&dest)?;
        } else if let Ok(Some(link)) = ent.link_name() {
            let s = link.to_string_lossy();
            if !link.is_absolute() && !s.contains("..") && !s.contains('/') && !s.contains('\\') {
                if let Some(p) = dest.parent() { fs::create_dir_all(p)?; }
                let _ = fs::remove_file(&dest);
                #[cfg(unix)]
                let _ = std::os::unix::fs::symlink(&link, &dest);
            }
        }
    }
    Ok(())
}

pub fn dir_size_bytes(dir: &Path) -> u64 {
    WalkDir::new(dir).follow_links(false).into_iter().flatten().filter(|e| e.file_type().is_file()).map(|e| e.metadata().map(|m| m.len()).unwrap_or(0)).sum()
}
pub fn strip_html_fallback(html: &str) -> String {
    let doc = dom_query::Document::from(html);
    doc.select("script, style, noscript, svg, template").remove();
    html_escape::decode_html_entities(&doc.text().to_string()).into_owned()
}
pub fn now_unix_secs() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0) }
pub fn now_unix_ms() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0) }
pub fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut chars = s.chars();
    let head: String = chars.by_ref().take(max_chars.saturating_sub(1)).collect();
    if chars.next().is_some() { format!("{head}…") } else { s.to_string() }
}
pub fn read_bounded_stdin(max_bytes: u64) -> Option<String> {
    let mut s = String::new();
    let _ = std::io::stdin().take(max_bytes).read_to_string(&mut s);
    let t = s.trim().to_string();
    (!t.is_empty()).then_some(t)
}
pub(crate) fn is_git_url(src: &str) -> bool {
    src.starts_with("http://") || src.starts_with("https://") || src.starts_with("git@")
}
pub(crate) fn git_clone_temp(src: &str, kind: &str) -> Result<(PathBuf, tempfile::TempDir)> {
    let tmp = tempfile::tempdir().with_context(|| format!("create temp dir for {kind}"))?;
    if !std::process::Command::new("git").args(["clone", "--depth", "1", src]).arg(tmp.path()).status().with_context(|| format!("git clone {kind}"))?.success() {
        anyhow::bail!("git clone failed for {kind} {src}");
    }
    Ok((tmp.path().to_path_buf(), tmp))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn webpki_fallback_tls_client_builds_with_strict_roots_and_alpn() {
        let cfg = webpki_rustls_client_config();
        assert_eq!(cfg.alpn_protocols, vec![b"h2".to_vec(), b"http/1.1".to_vec()]);
        let client = Client::builder().tls_backend_preconfigured(cfg).build().expect("webpki preconfigured client must build");
        let _ = client;
        assert!(build_http_client(|b| b.user_agent("mochi-test")).is_ok());
    }
}
