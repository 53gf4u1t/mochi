//! Verified Result Report / Walk-through bundle generator (`evidence.json`, `walkthrough.md`,
//! `walkthrough.html`) and live Probe verifier.

use crate::{
    cache::SpecCache, fs_util::{atomic_write, safe_rel_path, save_json_atomic, truncate_chars},
    ledger::{ProbeMeta, load_probe_meta, probe_header_stake, probe_header_summary_and_context},
    media::{detect_verified_image_ext, encode_base64, resolve_media_abs_path},
    probe::{ProbeReport, ProbeSpec, SubjectiveEvaluator},
    probe_runner::{MAX_VERIFIED_IMAGE_BYTES, ProbeRunner, canonical_allowed_image_roots, read_contained_verified_image},
    rust_probe::{load_rust_probe_async_caged, probe_dir_for, probe_source_path_in},
    session::sanitize_slug, system_log::now_utc_ms_and_iso,
};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::{collections::{BTreeMap, HashSet}, fmt::Write as _, fs::{self, File}, io::{Cursor, Read}, path::{Path, PathBuf}, process::Stdio, sync::atomic::{AtomicU64, Ordering}, time::Duration};
use tokio::io::{AsyncRead, AsyncReadExt};

const GIT_TIMEOUT_SECS: u64 = 5;
const GIT_STDOUT_CAP_BYTES: usize = 128 * 1024;
const GIT_STDERR_CAP_BYTES: usize = 8 * 1024;
const MAX_EVIDENCE_BYTES: u64 = 32 * 1024 * 1024;
const MAX_PROBE_SOURCE_BYTES: u64 = 4 * 1024 * 1024;
const REPORTS_SUBDIR: &str = "reports";
const LATEST_POINTER_FILE: &str = "latest.json";
const EVIDENCE_FILE: &str = "evidence.json";
const MARKDOWN_FILE: &str = "walkthrough.md";
const HTML_FILE: &str = "walkthrough.html";
const REDACTED_PRIVATE_SUMMARY: &str = "held-out private case";
static RUN_SEQ: AtomicU64 = AtomicU64::new(1);

const WALKTHROUGH_CSS: &str = r#":root { --crust:#11111b; --mantle:#181825; --base:#1e1e2e; --surface0:#313244; --surface1:#45475a; --overlay0:#6c7086; --subtext0:#a6adc8; --text:#cdd6f4; --accent:#cba6f7; --blue:#89b4fa; --teal:#94e2d5; --green:#a6e3a1; --yellow:#f9e2af; --peach:#fab387; --red:#f38ba8; }
@media (prefers-color-scheme: light) { :root { --crust:#dce0e8; --mantle:#e6e9ef; --base:#eff1f5; --surface0:#ccd0da; --surface1:#bcc0cc; --overlay0:#8c8fa1; --subtext0:#6c6f85; --text:#4c4f69; --accent:#8839ef; --blue:#1e66f5; --teal:#179299; --green:#40a02b; --yellow:#df8e1d; --peach:#fe640b; --red:#d20f39; } }
* { box-sizing:border-box; } body { margin:0; background:var(--base); color:var(--text); font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Inter,sans-serif; line-height:1.55; font-size:14px; }
.wrap { max-width:1080px; margin:0 auto; padding:28px 20px 64px; } .hero { background:var(--mantle); border:1px solid var(--surface0); border-radius:14px; padding:22px 24px; margin-bottom:18px; }
.hero-top { display:flex; flex-wrap:wrap; align-items:center; gap:12px; justify-content:space-between; } .brand { font-weight:700; font-size:18px; letter-spacing:-0.01em; color:var(--accent); }
.badge { display:inline-block; padding:4px 12px; border-radius:999px; font-weight:700; font-size:12px; letter-spacing:0.04em; }
.verdict-pass { background:color-mix(in srgb,var(--green) 18%,transparent); color:var(--green); border:1px solid var(--green); }
.verdict-partial { background:color-mix(in srgb,var(--yellow) 18%,transparent); color:var(--yellow); border:1px solid var(--yellow); }
.verdict-escalated { background:color-mix(in srgb,var(--peach) 18%,transparent); color:var(--peach); border:1px solid var(--peach); }
.verdict-fail { background:color-mix(in srgb,var(--red) 18%,transparent); color:var(--red); border:1px solid var(--red); }
.pill { display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:600; background:var(--surface0); color:var(--subtext0); }
.pill-pass { background:color-mix(in srgb,var(--green) 16%,transparent); color:var(--green); } .pill-fail { background:color-mix(in srgb,var(--red) 16%,transparent); color:var(--red); }
.meta-row { display:flex; flex-wrap:wrap; gap:14px; margin-top:12px; color:var(--subtext0); font-size:12px; } .meta-row code { color:var(--text); background:var(--crust); padding:2px 6px; border-radius:5px; }
.card { background:var(--mantle); border:1px solid var(--surface0); border-radius:12px; padding:18px 20px; margin-bottom:16px; }
h2 { margin:0 0 10px; font-size:15px; color:var(--accent); letter-spacing:0.01em; } h3 { margin:0; font-size:15px; } .pre-text { white-space:pre-wrap; word-break:break-word; margin:0; }
.telemetry-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(140px,1fr)); gap:10px; margin-bottom:16px; }
.kpi { background:var(--mantle); border:1px solid var(--surface0); border-radius:10px; padding:12px 14px; } .kpi-label { font-size:11px; text-transform:uppercase; letter-spacing:0.05em; color:var(--subtext0); } .kpi-val { font-size:16px; font-weight:700; margin-top:2px; color:var(--text); word-break:break-word; }
details > summary { cursor:pointer; font-weight:600; color:var(--accent); list-style:none; } details > summary::-webkit-details-marker { display:none; }
pre { background:var(--crust); border:1px solid var(--surface0); border-radius:8px; padding:12px; overflow-x:auto; font-size:12px; margin:10px 0; } code { font-family:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace; font-size:12px; }
table { width:100%; border-collapse:collapse; margin-top:10px; font-size:13px; } th, td { text-align:left; padding:8px 10px; border-bottom:1px solid var(--surface0); vertical-align:top; } th { color:var(--subtext0); font-size:11px; text-transform:uppercase; letter-spacing:0.04em; }
.num { text-align:right; font-variant-numeric:tabular-nums; } .ins { color:var(--green); font-weight:600; } .del { color:var(--red); font-weight:600; }
.probe-head { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:10px; margin-bottom:10px; } .probe-badges { display:flex; flex-wrap:wrap; gap:6px; align-items:center; }
.repro-bar { display:flex; align-items:center; justify-content:space-between; gap:10px; background:var(--crust); border:1px solid var(--surface0); border-radius:8px; padding:8px 12px; margin:10px 0; }
.copy-btn { background:var(--surface0); color:var(--text); border:1px solid var(--surface1); border-radius:6px; padding:4px 10px; font-size:12px; cursor:pointer; } .copy-btn:hover { background:var(--surface1); }
.private-note { margin-top:10px; padding:9px 12px; border-radius:8px; background:var(--crust); border:1px dashed var(--surface1); color:var(--subtext0); font-size:12px; }
.gallery { display:grid; grid-template-columns:repeat(auto-fill,minmax(220px,1fr)); gap:12px; margin-top:12px; }
.proof-card { margin:0; background:var(--crust); border:1px solid var(--surface0); border-radius:10px; overflow:hidden; display:flex; flex-direction:column; }
.proof-card img { width:100%; height:180px; object-fit:contain; background:#00000022; cursor:zoom-in; display:block; } .proof-card figcaption { padding:8px 10px; font-size:11px; color:var(--subtext0); word-break:break-word; }
.lightbox { position:fixed; inset:0; background:rgba(17,17,27,0.92); display:flex; flex-direction:column; align-items:center; justify-content:center; padding:24px; z-index:9999; } .lightbox[hidden] { display:none; }
.lightbox img { max-width:92vw; max-height:82vh; border-radius:8px; box-shadow:0 12px 40px rgba(0,0,0,0.6); } .lightbox-cap { color:#cdd6f4; margin-top:12px; font-size:13px; text-align:center; max-width:90vw; }
.lightbox-close { position:fixed; top:18px; right:22px; background:#313244; color:#cdd6f4; border:1px solid #45475a; border-radius:8px; padding:6px 12px; cursor:pointer; font-weight:600; }"#;

// Static offline lightbox & copy script (zero dynamic interpolation)
const WALKTHROUGH_LIGHTBOX: &str = r#"<div id="lightbox" class="lightbox" hidden><button type="button" id="lb-close" class="lightbox-close">Close (Esc)</button><img id="lb-img" src="" alt=""><div id="lb-cap" class="lightbox-cap"></div></div>
<script>(function(){
var lb=document.getElementById('lightbox'),lbImg=document.getElementById('lb-img'),lbCap=document.getElementById('lb-cap');
function closeLb(){lb.hidden=true;lbImg.src='';}
document.querySelectorAll('.proof-card img').forEach(function(img){img.addEventListener('click',function(){lbImg.src=img.src;lbImg.alt=img.alt;lbCap.textContent=img.dataset.caption||img.alt||'';lb.hidden=false;});});
document.getElementById('lb-close').addEventListener('click',closeLb);
lb.addEventListener('click',function(e){if(e.target===lb)closeLb();});
document.addEventListener('keydown',function(e){if(e.key==='Escape'&&!lb.hidden)closeLb();});
document.querySelectorAll('.copy-btn').forEach(function(btn){btn.addEventListener('click',function(){var t=btn.dataset.copy||'';if(navigator.clipboard&&navigator.clipboard.writeText){navigator.clipboard.writeText(t).then(function(){var p=btn.textContent;btn.textContent='Copied';setTimeout(function(){btn.textContent=p;},1200);});}});});
})();</script>
</body></html>
"#;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WalkthroughVerdict { VerifiedPass, Partial, Escalated, Failed }
impl WalkthroughVerdict {
    pub fn label(&self) -> &'static str { match self { Self::VerifiedPass => "VERIFIED PASS", Self::Partial => "PARTIAL", Self::Escalated => "ESCALATED", Self::Failed => "FAILED" } }
    fn css_class(self) -> &'static str { match self { Self::VerifiedPass => "verdict-pass", Self::Partial => "verdict-partial", Self::Escalated => "verdict-escalated", Self::Failed => "verdict-fail" } }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProofArtifact {
    pub label: String, pub case_id: String, pub is_private: bool, pub rel_path: String,
    pub mime_type: String, pub bytes: u64, pub width: Option<u32>, pub height: Option<u32>, pub blake3: String,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaseProof {
    pub id: String, pub is_private: bool, pub passed: bool, pub from_cache: bool,
    pub elapsed_ms: u64, pub summary: String, pub observed_preview: Option<String>, pub artifacts: Vec<ProofArtifact>,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProbeProof {
    pub name: String, pub summary: String, pub rationale: String, pub stake: Option<String>, pub constraints: Vec<String>,
    pub probe_source_hash: Option<String>, pub all_passed: bool, pub cleanup_ok: bool, pub elapsed_ms: u64,
    pub public_passed: usize, pub public_total: usize, pub private_passed: usize, pub private_total: usize,
    pub reproduce_cmd: String, pub cases: Vec<CaseProof>, pub artifacts: Vec<ProofArtifact>,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChangedFile { pub path: String, pub insertions: Option<usize>, pub deletions: Option<usize>, pub status: String }
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffSummary { pub is_git_repo: bool, pub branch: Option<String>, pub head_commit: Option<String>, pub stat_text: String, pub files: Vec<ChangedFile> }
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RunTelemetrySnapshot {
    pub turns: usize, pub wall_ms: u64, pub input_tokens: usize, pub cached_tokens: usize, pub cache_hit_pct: f64,
    pub output_tokens: usize, pub reasoning_tokens: usize, pub cost_usd: f64, pub self_prunes: usize, pub model: String,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalkthroughInput {
    pub conv_dir: PathBuf, pub workspace: PathBuf, pub project_id: String, pub conversation_id: String,
    pub goal: String, pub summary: String, pub escalated: bool, pub failed: bool,
    pub probes: Vec<(Option<ProbeMeta>, ProbeReport)>, pub probes_dir: Option<PathBuf>, pub telemetry: RunTelemetrySnapshot, pub show_private_details: bool,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalkthroughReport {
    pub run_id: String, pub created_at_ms: u64, pub created_at_iso: String, pub project_id: String, pub conversation_id: String,
    pub workspace: String, pub goal: String, pub summary: String, pub verdict: WalkthroughVerdict, pub diff: DiffSummary,
    pub probes: Vec<ProbeProof>, pub telemetry: RunTelemetrySnapshot,
    pub report_dir: PathBuf, pub markdown_path: PathBuf, pub html_path: PathBuf, pub evidence_path: PathBuf,
}
impl WalkthroughReport {
    pub fn probes_passed(&self) -> usize { self.probes.iter().filter(|p| p.all_passed).count() }
    pub fn visual_proof_count(&self) -> usize { self.probes.iter().map(|p| p.artifacts.len()).sum() }
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WalkthroughIndexEntry {
    pub run_id: String, pub created_at_ms: u64, pub created_at_iso: String, pub verdict: WalkthroughVerdict,
    pub goal_preview: String, pub probes_passed: usize, pub probes_total: usize, pub visual_proofs: usize,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveProbeCheck {
    pub name: String, pub recorded_passed: bool, pub live_passed: bool, pub source_hash_matched: bool,
    pub missing: bool, #[serde(default)] pub skipped_subjective: usize, pub detail: String,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveVerifyReport { pub matches_report: bool, pub all_passed_now: bool, pub probes: Vec<LiveProbeCheck> }
#[derive(Debug, Serialize, Deserialize)]
struct LatestPointer { run_id: String, created_at_ms: u64, created_at_iso: String, verdict: WalkthroughVerdict }

fn validate_run_id(run_id: &str) -> Result<()> {
    if run_id.is_empty() || run_id.len() > 128 || !run_id.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-')) {
        bail!("invalid report run_id '{run_id}' (must match [A-Za-z0-9_-]{{1,128}})");
    }
    Ok(())
}

fn is_safe_probe_slug(name: &str) -> bool {
    !name.is_empty() && name.len() <= 128 && !name.contains('/') && !name.contains('\\') && !name.contains("..") && !name.contains('\0') && name != "."
}

fn generate_run_id(created_at_ms: u64) -> String {
    let (seq, rand) = (RUN_SEQ.fetch_add(1, Ordering::Relaxed), fastrand::u16(..));
    let stamp = jiff::Timestamp::from_millisecond(created_at_ms as i64).map(|ts| ts.strftime("%Y%m%dT%H%M%SZ").to_string()).unwrap_or_else(|_| created_at_ms.to_string());
    format!("run-{stamp}-{seq:02x}{rand:04x}")
}

fn derive_verdict(input: &WalkthroughInput) -> WalkthroughVerdict {
    if input.failed { return WalkthroughVerdict::Failed; }
    if input.escalated || input.probes.iter().any(|(_, r)| r.outcomes.iter().any(|o| o.escalated)) { return WalkthroughVerdict::Escalated; }
    if input.probes.is_empty() { return WalkthroughVerdict::Partial; }
    if input.probes.iter().all(|(_, r)| r.all_passed()) { return WalkthroughVerdict::VerifiedPass; }
    if input.probes.iter().any(|(_, r)| r.all_passed() || r.outcomes.iter().any(|o| o.passed && !o.escalated && !o.skipped)) { WalkthroughVerdict::Partial } else { WalkthroughVerdict::Failed }
}

fn hash_probe_source_file(probes_dir: &Path, probe_name: &str) -> Result<Option<String>> {
    if !is_safe_probe_slug(probe_name) { return Ok(None); }
    let rs_path = probe_source_path_in(&probe_dir_for(probes_dir, probe_name));
    let meta = match fs::symlink_metadata(&rs_path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e).with_context(|| format!("inspect {}", rs_path.display())),
    };
    if meta.file_type().is_symlink() || !meta.file_type().is_file() { return Ok(None); }
    Ok(Some(blake3::hash(&read_regular_bounded(&rs_path, MAX_PROBE_SOURCE_BYTES)?).to_hex().to_string()))
}

fn format_reproduce_cmd(probe_name: &str) -> String {
    if !probe_name.is_empty() && probe_name.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.')) {
        format!("mochi probe run {probe_name}")
    } else {
        format!("mochi probe run '{}'", probe_name.replace('\'', "'\\''"))
    }
}

fn resolve_probe_meta_fields(meta: Option<&ProbeMeta>, probes_dir: Option<&Path>, probe_name: &str) -> (String, String, Option<String>, Vec<String>) {
    let loaded = if meta.is_none() && let Some(dir) = probes_dir && is_safe_probe_slug(probe_name) {
        load_probe_meta(&probe_dir_for(dir, probe_name)).ok().flatten()
    } else { None };
    if let Some(m) = meta.or(loaded.as_ref()) {
        return (m.summary.clone(), m.rationale.clone(), (m.stake > 0).then(|| format!("{}/10", m.stake.min(10))), m.constraints.clone());
    }
    if let Some(dir) = probes_dir && is_safe_probe_slug(probe_name) {
        let rs_path = probe_source_path_in(&probe_dir_for(dir, probe_name));
        if let Ok(bytes) = read_regular_bounded(&rs_path, MAX_PROBE_SOURCE_BYTES) && let Ok(src) = String::from_utf8(bytes) {
            let (summary, context) = probe_header_summary_and_context(&src);
            return (summary.unwrap_or_default(), context.unwrap_or_default(), probe_header_stake(&src).map(|s| format!("{s}/10")), Vec::new());
        }
    }
    (String::new(), String::new(), None, Vec::new())
}

async fn read_capped_async<R: AsyncRead + Unpin>(mut reader: R, cap: usize) -> Vec<u8> {
    let (mut out, mut chunk) = (Vec::with_capacity(4096.min(cap)), [0u8; 4096]);
    while let Ok(n) = reader.read(&mut chunk).await {
        if n == 0 { break; }
        let take = cap.saturating_sub(out.len()).min(n);
        if take > 0 { out.extend_from_slice(&chunk[..take]); }
    }
    out
}

async fn run_git_bounded(workspace: &Path, args: &[&str]) -> Option<(bool, String)> {
    use process_wrap::tokio::{CommandWrap, KillOnDrop};
    #[cfg(unix)] use process_wrap::tokio::ProcessGroup;

    let mut wrap = CommandWrap::with_new("git", |cmd| {
        cmd.args(["-c", "core.quotepath=false"]).args(args).current_dir(workspace)
            .env("GIT_TERMINAL_PROMPT", "0").env("LC_ALL", "C").stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    });
    #[cfg(unix)] wrap.wrap(ProcessGroup::leader());
    wrap.wrap(KillOnDrop);

    let mut child = wrap.spawn().ok()?;
    let (stdout, stderr) = (child.stdout().take()?, child.stderr().take()?);
    let run = async {
        let (out_bytes, _err, status) = tokio::join!(read_capped_async(stdout, GIT_STDOUT_CAP_BYTES), read_capped_async(stderr, GIT_STDERR_CAP_BYTES), child.wait());
        (status.map(|s| s.success()).unwrap_or(false), String::from_utf8_lossy(&out_bytes).into_owned())
    };
    match tokio::time::timeout(Duration::from_secs(GIT_TIMEOUT_SECS), run).await {
        Ok(res) => Some(res),
        Err(_) => { let _ = Box::into_pin(child.kill()).await; None }
    }
}

fn porcelain_status_label(xy: &str) -> String {
    match xy {
        "??" => "untracked".into(), "!!" => "ignored".into(),
        s if s.contains('R') => "renamed".into(), s if s.contains('C') => "copied".into(),
        s if s.contains('A') => "added".into(), s if s.contains('D') => "deleted".into(),
        s if s.contains('U') => "conflicted".into(), s if s.contains('M') => "modified".into(),
        other => other.trim().to_string(),
    }
}

fn parse_numstat(raw: &str) -> BTreeMap<String, (Option<usize>, Option<usize>)> {
    let mut map = BTreeMap::new();
    for line in raw.lines() {
        let mut parts = line.splitn(3, '\t');
        let (Some(ins_s), Some(del_s), Some(path)) = (parts.next(), parts.next(), parts.next()) else { continue };
        let path = path.trim();
        if path.is_empty() { continue; }
        let parse = |s: &str| if s == "-" { None } else { s.parse::<usize>().ok() };
        map.insert(path.to_string(), (parse(ins_s), parse(del_s)));
    }
    map
}

fn merge_git_files(porcelain: &str, numstat: &str) -> Vec<ChangedFile> {
    let stats = parse_numstat(numstat);
    let mut by_path: BTreeMap<String, ChangedFile> = BTreeMap::new();
    for line in porcelain.lines() {
        if line.len() < 4 { continue; }
        let (xy, raw_path) = (&line[..2], line[3..].trim());
        if raw_path.is_empty() { continue; }
        let path = raw_path.rsplit_once(" -> ").map_or(raw_path, |(_, new_p)| new_p).to_string();
        let (insertions, deletions) = stats.get(&path).copied().unwrap_or((None, None));
        by_path.insert(path.clone(), ChangedFile { path, insertions, deletions, status: porcelain_status_label(xy) });
    }
    for (path, (insertions, deletions)) in stats {
        by_path.entry(path.clone()).or_insert_with(|| ChangedFile { path, insertions, deletions, status: "modified".into() });
    }
    by_path.into_values().collect()
}

async fn capture_git_diff(workspace: &Path) -> DiffSummary {
    if !workspace.is_dir() { return DiffSummary::default(); }
    let Some((true, inside)) = run_git_bounded(workspace, &["rev-parse", "--is-inside-work-tree"]).await else { return DiffSummary::default(); };
    if inside.trim() != "true" { return DiffSummary::default(); }

    let (branch_res, head_res, porcelain_res) = tokio::join!(
        run_git_bounded(workspace, &["rev-parse", "--abbrev-ref", "HEAD"]),
        run_git_bounded(workspace, &["rev-parse", "--short", "HEAD"]),
        run_git_bounded(workspace, &["status", "--porcelain"])
    );
    let non_empty = |res: Option<(bool, String)>| res.filter(|(ok, s)| *ok && !s.trim().is_empty()).map(|(_, s)| s.trim().to_string());
    let head_commit = non_empty(head_res);
    let branch = match non_empty(branch_res) {
        Some(b) => Some(b),
        None => non_empty(run_git_bounded(workspace, &["symbolic-ref", "--short", "HEAD"]).await),
    };
    let (stat_args, numstat_args): (&[&str], &[&str]) = if head_commit.is_some() { (&["diff", "--stat", "HEAD"], &["diff", "--numstat", "HEAD"]) } else { (&["diff", "--stat"], &["diff", "--numstat"]) };
    let (stat_res, numstat_res) = tokio::join!(run_git_bounded(workspace, stat_args), run_git_bounded(workspace, numstat_args));
    let stat_text = stat_res.filter(|(ok, _)| *ok).map(|(_, s)| s.trim_end().to_string()).unwrap_or_default();
    let numstat_raw = numstat_res.filter(|(ok, _)| *ok).map(|(_, s)| s).unwrap_or_default();
    let porcelain_raw = porcelain_res.filter(|(ok, _)| *ok).map(|(_, s)| s).unwrap_or_default();
    DiffSummary { is_git_repo: true, branch, head_commit, stat_text, files: merge_git_files(&porcelain_raw, &numstat_raw) }
}

/// Generates a complete Walkthrough verification report (`evidence.json`, `walkthrough.md`,
/// `walkthrough.html`, archived `proof/` images, and atomic `latest.json` pointer) strictly
/// inside `<conv_dir>/reports/<run_id>/`. Never writes inside `input.workspace`.
pub async fn generate_and_save_walkthrough(input: WalkthroughInput) -> Result<WalkthroughReport> {
    let diff = capture_git_diff(&input.workspace).await;
    tokio::task::spawn_blocking(move || build_and_persist_walkthrough(input, diff)).await.context("walkthrough report generation task panicked")?
}

fn build_and_persist_walkthrough(input: WalkthroughInput, diff: DiffSummary) -> Result<WalkthroughReport> {
    let (created_at_ms, created_at_iso) = now_utc_ms_and_iso();
    let run_id = generate_run_id(created_at_ms);
    validate_run_id(&run_id)?;
    let reports_root = input.conv_dir.join(REPORTS_SUBDIR);
    let report_dir = reports_root.join(&run_id);
    fs::create_dir_all(&report_dir).with_context(|| format!("create report directory {}", report_dir.display()))?;

    let (verdict, allowed_roots, data_dir) = (derive_verdict(&input), canonical_allowed_image_roots(&input.workspace), crate::config::UserSettings::data_dir());
    let mut probe_proofs = Vec::with_capacity(input.probes.len());

    for (meta_opt, probe_report) in &input.probes {
        let probe_slug = sanitize_slug(&probe_report.probe_name);
        let (summary, rationale, stake, constraints) = resolve_probe_meta_fields(meta_opt.as_ref(), input.probes_dir.as_deref(), &probe_report.probe_name);
        let probe_source_hash = match input.probes_dir.as_deref() { Some(dir) => hash_probe_source_file(dir, &probe_report.probe_name)?, None => None };
        let (mut public_passed, mut public_total, mut private_passed, mut private_total, mut private_seq, mut artifact_seq) = (0, 0, 0, 0, 0usize, 0usize);
        let (mut cases, mut probe_artifacts) = (Vec::with_capacity(probe_report.outcomes.len()), Vec::new());

        for outcome in &probe_report.outcomes {
            let case_ok = outcome.passed && !outcome.escalated;
            if outcome.is_private { private_total += 1; private_seq += 1; if case_ok { private_passed += 1; } }
            else { public_total += 1; if case_ok { public_passed += 1; } }

            let redact = outcome.is_private && !input.show_private_details;
            let case_id = if redact { format!("private#{private_seq}") } else { outcome.request_id.clone() };
            let case_summary = if redact {
                if outcome.escalated { format!("{REDACTED_PRIVATE_SUMMARY} (escalated)") }
                else if outcome.passed { format!("{REDACTED_PRIVATE_SUMMARY} (passed)") }
                else { REDACTED_PRIVATE_SUMMARY.into() }
            } else { outcome.summary.clone() };
            let observed_preview = if redact { None } else { outcome.observed_preview.clone() };

            let mut case_artifacts = Vec::new();
            if !redact {
                let mut seen_canon = HashSet::new();
                for raw_media in &outcome.media_paths {
                    let resolved = if raw_media.starts_with("media://") {
                        resolve_media_abs_path(&data_dir, raw_media).and_then(|abs| {
                            let bytes = read_regular_bounded(&abs, MAX_VERIFIED_IMAGE_BYTES).ok()?;
                            let (ext, mime) = detect_verified_image_ext(&bytes)?;
                            Some((abs, bytes, ext, mime))
                        })
                    } else if !allowed_roots.is_empty() {
                        read_contained_verified_image(raw_media, &input.workspace, &allowed_roots)
                    } else { None };
                    let Some((canon, bytes, ext, mime)) = resolved else { continue };
                    if !seen_canon.insert(canon.clone()) { continue; }
                    artifact_seq += 1;
                    let safe_stem = sanitize_slug(canon.file_stem().and_then(|s| s.to_str()).unwrap_or("proof"));
                    let rel_path = format!("proof/{probe_slug}/{artifact_seq:02}_{safe_stem}.{ext}");
                    let dst_path = report_dir.join(&rel_path);
                    atomic_write(&dst_path, &bytes).with_context(|| format!("archive proof image {}", dst_path.display()))?;
                    let (width, height) = image::ImageReader::new(Cursor::new(&bytes)).with_guessed_format().ok().and_then(|r| r.into_dimensions().ok()).map_or((None, None), |(w, h)| (Some(w), Some(h)));
                    let artifact = ProofArtifact {
                        label: format!("{case_id}: {safe_stem}.{ext}"), case_id: case_id.clone(), is_private: outcome.is_private,
                        rel_path, mime_type: mime.to_string(), bytes: bytes.len() as u64, width, height, blake3: blake3::hash(&bytes).to_hex().to_string(),
                    };
                    probe_artifacts.push(artifact.clone());
                    case_artifacts.push(artifact);
                }
            }
            cases.push(CaseProof { id: case_id, is_private: outcome.is_private, passed: case_ok, from_cache: outcome.from_cache, elapsed_ms: 0, summary: case_summary, observed_preview, artifacts: case_artifacts });
        }
        probe_proofs.push(ProbeProof {
            name: probe_report.probe_name.clone(), summary, rationale, stake, constraints, probe_source_hash,
            all_passed: probe_report.all_passed(), cleanup_ok: probe_report.cleanup_ok, elapsed_ms: probe_report.elapsed_ms,
            public_passed, public_total, private_passed, private_total, reproduce_cmd: format_reproduce_cmd(&probe_report.probe_name), cases, artifacts: probe_artifacts,
        });
    }

    let (evidence_path, markdown_path, html_path) = (report_dir.join(EVIDENCE_FILE), report_dir.join(MARKDOWN_FILE), report_dir.join(HTML_FILE));
    let report = WalkthroughReport {
        run_id: run_id.clone(), created_at_ms, created_at_iso: created_at_iso.clone(), project_id: input.project_id,
        conversation_id: input.conversation_id, workspace: input.workspace.display().to_string(), goal: input.goal, summary: input.summary,
        verdict, diff, probes: probe_proofs, telemetry: input.telemetry, report_dir,
        markdown_path: markdown_path.clone(), html_path: html_path.clone(), evidence_path: evidence_path.clone(),
    };
    save_json_atomic(&evidence_path, &report).with_context(|| format!("save {}", evidence_path.display()))?;
    atomic_write(&markdown_path, render_walkthrough_markdown(&report).as_bytes()).with_context(|| format!("save {}", markdown_path.display()))?;
    atomic_write(&html_path, render_walkthrough_html(&report).as_bytes()).with_context(|| format!("save {}", html_path.display()))?;
    let latest_path = reports_root.join(LATEST_POINTER_FILE);
    save_json_atomic(&latest_path, &LatestPointer { run_id, created_at_ms, created_at_iso, verdict }).with_context(|| format!("update {}", latest_path.display()))?;
    Ok(report)
}

fn md_cell(s: &str) -> String { s.replace('\\', "\\\\").replace('|', "\\|").replace('\r', "").replace('\n', " ") }
fn format_duration_short(ms: u64) -> String {
    if ms < 1000 { format!("{ms}ms") } else if ms < 60_000 { format!("{:.1}s", ms as f64 / 1000.0) } else { let s = ms / 1000; format!("{}m{:02}s", s / 60, s % 60) }
}
fn format_bytes_human(bytes: u64) -> String {
    if bytes < 1024 { format!("{bytes} B") } else if bytes < 1024 * 1024 { format!("{:.1} KiB", bytes as f64 / 1024.0) } else { format!("{:.2} MiB", bytes as f64 / (1024.0 * 1024.0)) }
}
fn has_unredacted_private_cases(probe: &ProbeProof) -> bool {
    probe.cases.iter().any(|c| c.is_private && (!c.summary.starts_with(REDACTED_PRIVATE_SUMMARY) || c.observed_preview.is_some() || !c.artifacts.is_empty()))
}

fn write_md_case_table(out: &mut String, heading: &str, cases: &[&CaseProof]) {
    if cases.is_empty() { return; }
    let _ = writeln!(out, "| {heading} | Result | Cache | Summary |\n| --- | --- | --- | --- |");
    for c in cases {
        let mut detail = c.summary.clone();
        if let Some(obs) = c.observed_preview.as_deref().filter(|s| !s.is_empty()) { let _ = write!(detail, " (observed: {obs})"); }
        let _ = writeln!(out, "| `{}` | {} | {} | {} |", md_cell(&c.id), if c.passed { "PASS" } else { "FAIL" }, if c.from_cache { "cached" } else { "live" }, md_cell(&detail));
    }
    let _ = writeln!(out);
}

pub fn render_walkthrough_markdown(report: &WalkthroughReport) -> String {
    let mut out = String::with_capacity(4096);
    let vl = report.verdict.label();
    let _ = writeln!(
        out, "# Mochi Verification Walkthrough — {vl}\n\n| Field | Value |\n| --- | --- |\n| **Verdict** | **{vl}** |\n| **Run ID** | `{}` |\n| **Timestamp** | {} |\n| **Workspace** | `{}` |\n| **Project / Conversation** | `{}` / `{}` |\n| **Probes** | {}/{} passed ({} visual proof(s)) |\n\n## Goal\n\n{}\n\n## Summary\n\n{}\n\n## Code Changes\n",
        md_cell(&report.run_id), md_cell(&report.created_at_iso), md_cell(&report.workspace),
        md_cell(&report.project_id), md_cell(&report.conversation_id), report.probes_passed(), report.probes.len(),
        report.visual_proof_count(), report.goal.trim(), report.summary.trim(),
    );

    if !report.diff.is_git_repo {
        let _ = writeln!(out, "_Workspace is not a git repository._\n");
    } else {
        let _ = writeln!(out, "- **Branch:** `{}`\n- **HEAD:** `{}`\n", report.diff.branch.as_deref().unwrap_or("(detached)"), report.diff.head_commit.as_deref().unwrap_or("(unborn)"));
        if !report.diff.stat_text.is_empty() { let _ = writeln!(out, "```text\n{}\n```\n", report.diff.stat_text); }
        if report.diff.files.is_empty() {
            let _ = writeln!(out, "_No working-tree changes detected._\n");
        } else {
            let _ = writeln!(out, "| Status | File | + | - |\n| --- | --- | ---: | ---: |");
            for f in &report.diff.files {
                let (ins, del) = (f.insertions.map_or_else(|| "-".into(), |n| format!("+{n}")), f.deletions.map_or_else(|| "-".into(), |n| format!("-{n}")));
                let _ = writeln!(out, "| {} | `{}` | {ins} | {del} |", md_cell(&f.status), md_cell(&f.path));
            }
            let _ = writeln!(out);
        }
    }

    let _ = writeln!(out, "## Probe Proof Matrix\n");
    if report.probes.is_empty() {
        let _ = writeln!(out, "> No Probes were executed for this run; verdict cannot be `VERIFIED PASS`.\n");
    } else {
        let _ = writeln!(out, "| Probe | Status | Public | Private | Cleanup | Time | Proofs |\n| --- | --- | ---: | ---: | --- | ---: | ---: |");
        for p in &report.probes {
            let _ = writeln!(out, "| `{}` | **{}** | {}/{} | {}/{} | {} | {} | {} |", md_cell(&p.name), if p.all_passed { "PASS" } else { "FAIL" }, p.public_passed, p.public_total, p.private_passed, p.private_total, if p.cleanup_ok { "OK" } else { "ERR" }, format_duration_short(p.elapsed_ms), p.artifacts.len());
        }
        let _ = writeln!(out);
        for p in &report.probes {
            let _ = writeln!(out, "### `{}` — {}\n", p.name, if p.all_passed { "PASS" } else { "FAIL" });
            if !p.summary.trim().is_empty() { let _ = writeln!(out, "- **Summary:** {}", p.summary.trim()); }
            if !p.rationale.trim().is_empty() { let _ = writeln!(out, "- **Rationale:** {}", p.rationale.trim()); }
            if let Some(stake) = p.stake.as_deref().filter(|s| !s.is_empty()) { let _ = writeln!(out, "- **Stake:** `{stake}`"); }
            if !p.constraints.is_empty() { let _ = writeln!(out, "- **Constraints:** {}", p.constraints.join("; ")); }
            if let Some(hash) = p.probe_source_hash.as_deref() { let _ = writeln!(out, "- **`probe.rs` BLAKE3:** `{hash}`"); }
            let _ = writeln!(out, "- **Reproduce:** `{}`\n", p.reproduce_cmd);

            let public_cases: Vec<&CaseProof> = p.cases.iter().filter(|c| !c.is_private).collect();
            write_md_case_table(&mut out, "Public Case", &public_cases);
            if p.private_total > 0 {
                if has_unredacted_private_cases(p) {
                    let _ = writeln!(out, "**Held-out private cases:** {}/{} passed\n", p.private_passed, p.private_total);
                    let priv_cases: Vec<&CaseProof> = p.cases.iter().filter(|c| c.is_private).collect();
                    write_md_case_table(&mut out, "Private Case", &priv_cases);
                } else {
                    let _ = writeln!(out, "**Held-out private cases:** {}/{} passed (`{REDACTED_PRIVATE_SUMMARY}` — details redacted)\n", p.private_passed, p.private_total);
                }
            }
            if !p.artifacts.is_empty() {
                let _ = writeln!(out, "#### Visual Proofs\n");
                for a in &p.artifacts {
                    let dims = match (a.width, a.height) { (Some(w), Some(h)) => format!("{w}x{h}, "), _ => String::new() };
                    let short_hash = &a.blake3[..a.blake3.len().min(12)];
                    let _ = writeln!(out, "![{}]({})\n_{} ({dims}{}, blake3 `{short_hash}`)_\n", a.label.replace(']', "\\]"), a.rel_path, a.label, format_bytes_human(a.bytes));
                }
            }
        }
    }

    let t = &report.telemetry;
    let _ = writeln!(out, "## Run Telemetry\n\n| Metric | Value |\n| --- | --- |");
    if !t.model.is_empty() { let _ = writeln!(out, "| Model | `{}` |", md_cell(&t.model)); }
    let _ = writeln!(out, "| Turns | {} |\n| Wall Time | {} |\n| Input Tokens | {} (cached: {}, {:.1}%) |\n| Output / Reasoning Tokens | {} / {} |\n| Self-Prunes | {} |\n| Estimated Cost | ${:.4} |", t.turns, format_duration_short(t.wall_ms), t.input_tokens, t.cached_tokens, t.cache_hit_pct, t.output_tokens, t.reasoning_tokens, t.self_prunes, t.cost_usd);
    out
}

fn read_proof_as_data_url(report_dir: &Path, artifact: &ProofArtifact) -> Option<String> {
    let clean_rel = safe_rel_path(Path::new(&artifact.rel_path)).ok()?;
    let (canon_root, canon_file) = (fs::canonicalize(report_dir).ok()?, fs::canonicalize(report_dir.join(&clean_rel)).ok()?);
    if !canon_file.starts_with(&canon_root) { return None; }
    let bytes = read_regular_bounded(&canon_file, MAX_VERIFIED_IMAGE_BYTES).ok().filter(|b| !b.is_empty())?;
    let (_ext, verified_mime) = detect_verified_image_ext(&bytes)?;
    Some(format!("data:{verified_mime};base64,{}", encode_base64(&bytes)))
}

fn h_esc(s: &str) -> String { html_escape::encode_double_quoted_attribute(s).replace('\'', "&#x27;") }

pub fn render_walkthrough_html(report: &WalkthroughReport) -> String {
    let mut html = String::with_capacity(16 * 1024);
    let title = format!("Mochi Walkthrough — {}", report.verdict.label());
    let _ = writeln!(html, "<!DOCTYPE html>\n<html lang=\"en\">\n<head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width, initial-scale=1\"><title>{}</title><style>\n{WALKTHROUGH_CSS}\n</style></head>\n<body><div class=\"wrap\">", h_esc(&title));
    let _ = writeln!(
        html, r#"<header class="hero"><div class="hero-top"><div class="brand">Mochi Verification Walkthrough</div><span class="badge {vc}">{vl}</span></div><div class="meta-row"><span>Run: <code>{rid}</code></span><span>Time: <code>{ts}</code></span><span>Workspace: <code>{ws}</code></span><span>Probes: <code>{pp}/{pt}</code></span><span>Visual Proofs: <code>{vp}</code></span></div></header>"#,
        vc = report.verdict.css_class(), vl = h_esc(report.verdict.label()), rid = h_esc(&report.run_id), ts = h_esc(&report.created_at_iso),
        ws = h_esc(&report.workspace), pp = report.probes_passed(), pt = report.probes.len(), vp = report.visual_proof_count(),
    );

    let t = &report.telemetry;
    let _ = writeln!(
        html, r#"<section class="telemetry-grid"><div class="kpi"><div class="kpi-label">Model</div><div class="kpi-val">{m}</div></div><div class="kpi"><div class="kpi-label">Turns / Wall</div><div class="kpi-val">{turns} · {wall}</div></div><div class="kpi"><div class="kpi-label">Input / Cache</div><div class="kpi-val">{inp} ({hit:.1}%)</div></div><div class="kpi"><div class="kpi-label">Output / Reason</div><div class="kpi-val">{out_t} / {reas}</div></div><div class="kpi"><div class="kpi-label">Cost / Prunes</div><div class="kpi-val">${cost:.4} · {prunes}</div></div></section><section class="card"><h2>Goal</h2><p class="pre-text">{goal}</p></section><section class="card"><h2>Summary</h2><p class="pre-text">{sum}</p></section><section class="card"><details open><summary>Code Changes ({fc} file(s))</summary>"#,
        m = h_esc(if t.model.is_empty() { "—" } else { &t.model }), turns = t.turns, wall = h_esc(&format_duration_short(t.wall_ms)),
        inp = t.input_tokens, hit = t.cache_hit_pct, out_t = t.output_tokens, reas = t.reasoning_tokens, cost = t.cost_usd, prunes = t.self_prunes,
        goal = h_esc(report.goal.trim()), sum = h_esc(report.summary.trim()), fc = report.diff.files.len(),
    );
    if !report.diff.is_git_repo {
        let _ = writeln!(html, r#"<p class="meta-row">Workspace is not a git repository.</p>"#);
    } else {
        let _ = writeln!(html, r#"<div class="meta-row"><span>Branch: <code>{}</code></span><span>HEAD: <code>{}</code></span></div>"#, h_esc(report.diff.branch.as_deref().unwrap_or("(detached)")), h_esc(report.diff.head_commit.as_deref().unwrap_or("(unborn)")));
        if !report.diff.stat_text.is_empty() { let _ = writeln!(html, "<pre><code>{}</code></pre>", h_esc(&report.diff.stat_text)); }
        if !report.diff.files.is_empty() {
            let _ = writeln!(html, r#"<table><thead><tr><th>Status</th><th>File</th><th class="num">+</th><th class="num">-</th></tr></thead><tbody>"#);
            for f in &report.diff.files {
                let (ins, del) = (f.insertions.map_or_else(|| "—".into(), |n| format!("+{n}")), f.deletions.map_or_else(|| "—".into(), |n| format!("-{n}")));
                let _ = writeln!(html, r#"<tr><td><span class="pill">{}</span></td><td><code>{}</code></td><td class="num ins">{}</td><td class="num del">{}</td></tr>"#, h_esc(&f.status), h_esc(&f.path), h_esc(&ins), h_esc(&del));
            }
            let _ = writeln!(html, "</tbody></table>");
        }
    }
    let _ = writeln!(html, "</details></section>\n<section class=\"card\"><h2>Probe Proof Matrix</h2>");
    if report.probes.is_empty() { let _ = writeln!(html, r#"<div class="private-note">No Probes were executed for this run; verdict cannot be VERIFIED PASS.</div>"#); }

    for p in &report.probes {
        let (sc, sl) = if p.all_passed { ("pill-pass", "PASS") } else { ("pill-fail", "FAIL") };
        let _ = write!(html, r#"<article class="card"><div class="probe-head"><h3><code>{}</code></h3><div class="probe-badges"><span class="pill {sc}">{sl}</span><span class="pill">Public {}/{}</span><span class="pill">Private {}/{}</span><span class="pill">Cleanup {}</span><span class="pill">{}</span>"#, h_esc(&p.name), p.public_passed, p.public_total, p.private_passed, p.private_total, if p.cleanup_ok { "OK" } else { "ERR" }, h_esc(&format_duration_short(p.elapsed_ms)));
        if let Some(stake) = p.stake.as_deref().filter(|s| !s.is_empty()) { let _ = write!(html, r#"<span class="pill">Stake {}</span>"#, h_esc(stake)); }
        if let Some(hash) = p.probe_source_hash.as_deref() { let _ = write!(html, r#"<span class="pill" title="{}">blake3:{}</span>"#, h_esc(hash), h_esc(&hash[..hash.len().min(12)])); }
        let _ = writeln!(html, "</div></div>");
        if !p.summary.trim().is_empty() { let _ = writeln!(html, "<p class=\"pre-text\">{}</p>", h_esc(p.summary.trim())); }
        if !p.rationale.trim().is_empty() { let _ = writeln!(html, "<p class=\"meta-row\"><span>Rationale: {}</span></p>", h_esc(p.rationale.trim())); }
        if !p.constraints.is_empty() {
            let _ = write!(html, "<div class=\"meta-row\">");
            for c in &p.constraints { let _ = write!(html, "<span class=\"pill\">{}</span>", h_esc(c)); }
            let _ = writeln!(html, "</div>");
        }
        let cmd_esc = h_esc(&p.reproduce_cmd);
        let _ = writeln!(html, r#"<div class="repro-bar"><code>{cmd_esc}</code><button type="button" class="copy-btn" data-copy="{cmd_esc}">Copy</button></div>"#);

        let show_priv = has_unredacted_private_cases(p);
        let visible: Vec<&CaseProof> = p.cases.iter().filter(|c| !c.is_private || show_priv).collect();
        if !visible.is_empty() {
            let _ = writeln!(html, "<table><thead><tr><th>Case</th><th>Result</th><th>Mode</th><th>Summary</th></tr></thead><tbody>");
            for c in visible {
                let (cc, cl) = if c.passed { ("pill-pass", "PASS") } else { ("pill-fail", "FAIL") };
                let _ = write!(html, r#"<tr><td><code>{}{}</code></td><td><span class="pill {cc}">{cl}</span></td><td>{}</td><td>{}"#, h_esc(&c.id), if c.is_private { " [private]" } else { "" }, if c.from_cache { "cached" } else { "live" }, h_esc(&c.summary));
                if let Some(obs) = c.observed_preview.as_deref().filter(|s| !s.is_empty()) { let _ = write!(html, "<details><summary>Observed</summary><pre><code>{}</code></pre></details>", h_esc(obs)); }
                let _ = writeln!(html, "</td></tr>");
            }
            let _ = writeln!(html, "</tbody></table>");
        }
        if p.private_total > 0 && !show_priv {
            let _ = writeln!(html, r#"<div class="private-note">Held-out private cases: <strong>{}/{}</strong> passed ({REDACTED_PRIVATE_SUMMARY} — details redacted).</div>"#, p.private_passed, p.private_total);
        }
        if !p.artifacts.is_empty() {
            let _ = writeln!(html, r#"<div class="gallery">"#);
            for a in &p.artifacts {
                let Some(data_url) = read_proof_as_data_url(&report.report_dir, a) else { continue };
                let dims = match (a.width, a.height) { (Some(w), Some(h)) => format!("{w}x{h} · "), _ => String::new() };
                let cap = h_esc(&format!("{} ({dims}{} · blake3:{})", a.label, format_bytes_human(a.bytes), &a.blake3[..a.blake3.len().min(12)]));
                let _ = writeln!(html, r#"<figure class="proof-card"><img src="{data_url}" alt="{}" data-caption="{cap}" loading="lazy"><figcaption>{cap}</figcaption></figure>"#, h_esc(&a.label));
            }
            let _ = writeln!(html, "</div>");
        }
        let _ = writeln!(html, "</article>");
    }
    let _ = writeln!(html, "</section></div>");
    html.push_str(WALKTHROUGH_LIGHTBOX);
    html
}

pub fn render_walkthrough_terminal(report: &WalkthroughReport, use_color: bool) -> String {
    let (bold, dim, reset, green, yellow, peach, red, cyan) = if use_color {
        ("\x1b[1m", "\x1b[2m", "\x1b[0m", "\x1b[32m", "\x1b[33m", "\x1b[38;5;216m", "\x1b[31m", "\x1b[36m")
    } else { ("", "", "", "", "", "", "", "") };
    let v_color = match report.verdict { WalkthroughVerdict::VerifiedPass => green, WalkthroughVerdict::Partial => yellow, WalkthroughVerdict::Escalated => peach, WalkthroughVerdict::Failed => red };

    let mut out = String::with_capacity(2048);
    let _ = writeln!(out, "{bold}{v_color}[{}]{reset} {bold}Mochi Verification Walkthrough{reset}  {dim}{}{reset}\n{dim}Time:{reset} {}  {dim}Workspace:{reset} {}\n{bold}Goal:{reset} {}", report.verdict.label(), report.run_id, report.created_at_iso, report.workspace, truncate_chars(&report.goal.replace('\n', " "), 200));
    if !report.summary.trim().is_empty() { let _ = writeln!(out, "{bold}Summary:{reset} {}", truncate_chars(&report.summary.replace('\n', " "), 240)); }

    let _ = writeln!(out);
    if report.diff.is_git_repo {
        let _ = writeln!(out, "{bold}Code Changes:{reset} branch={cyan}{}{reset} head={dim}{}{reset} ({} file(s))", report.diff.branch.as_deref().unwrap_or("(detached)"), report.diff.head_commit.as_deref().unwrap_or("(unborn)"), report.diff.files.len());
        for f in report.diff.files.iter().take(12) {
            let delta = match (f.insertions, f.deletions) { (Some(i), Some(d)) => format!(" ({green}+{i}{reset}/{red}-{d}{reset})"), _ => String::new() };
            let _ = writeln!(out, "  [{:<9}] {}{delta}", f.status, f.path);
        }
        if report.diff.files.len() > 12 { let _ = writeln!(out, "  {dim}... and {} more file(s){reset}", report.diff.files.len() - 12); }
    } else {
        let _ = writeln!(out, "{bold}Code Changes:{reset} {dim}(not a git repository){reset}");
    }

    let _ = writeln!(out, "\n{bold}Probes:{reset} {}/{} passed | {} visual proof(s)", report.probes_passed(), report.probes.len(), report.visual_proof_count());
    if report.probes.is_empty() {
        let _ = writeln!(out, "  {yellow}No Probes executed.{reset}");
    } else {
        for p in &report.probes {
            let (pc, pl) = if p.all_passed { (green, "PASS") } else { (red, "FAIL") };
            let _ = writeln!(out, "  {pc}[{pl}]{reset} {bold}{}{reset}  public={}/{}  private={}/{}  cleanup={}  time={}  proofs={}\n        {dim}reproduce:{reset} {}", p.name, p.public_passed, p.public_total, p.private_passed, p.private_total, if p.cleanup_ok { "ok" } else { "err" }, format_duration_short(p.elapsed_ms), p.artifacts.len(), p.reproduce_cmd);
            for c in p.cases.iter().filter(|c| !c.passed) {
                if c.is_private && !has_unredacted_private_cases(p) { let _ = writeln!(out, "        {red}fail:{reset} {REDACTED_PRIVATE_SUMMARY}"); }
                else { let _ = writeln!(out, "        {red}fail:{reset} {} — {}", c.id, truncate_chars(&c.summary.replace('\n', " "), 160)); }
            }
        }
    }

    let t = &report.telemetry;
    let _ = writeln!(out, "\n{bold}Telemetry:{reset} model={} turns={} wall={} in={} (cache {:.1}%) out={} cost=${:.4} prunes={}\n{dim}HTML:{reset} {}\n{dim}Markdown:{reset} {}", if t.model.is_empty() { "-" } else { &t.model }, t.turns, format_duration_short(t.wall_ms), t.input_tokens, t.cache_hit_pct, t.output_tokens, t.cost_usd, t.self_prunes, report.html_path.display(), report.markdown_path.display());
    out
}

pub fn format_chat_completion_card(report: &WalkthroughReport) -> String {
    let (pp, pt) = (report.probes_passed(), report.probes.len());
    let (pub_p, pub_t) = report.probes.iter().fold((0, 0), |(a, b), p| (a + p.public_passed, b + p.public_total));
    let (priv_p, priv_t) = report.probes.iter().fold((0, 0), |(a, b), p| (a + p.private_passed, b + p.private_total));
    let probe_line = if pt == 0 { "0 Probes executed".into() }
        else if priv_t > 0 { format!("{pp}/{pt} Probes PASS ({pub_p}/{pub_t} public + {priv_p}/{priv_t} private)") }
        else { format!("{pp}/{pt} Probes PASS ({pub_p}/{pub_t} public)") };
    let t = &report.telemetry;
    format!("[{}] {probe_line}\nVisual proofs: {} · Changed files: {} · {} turns · {} · ${:.4}\nUse `/report` to view walkthrough or open HTML report ({})", report.verdict.label(), report.visual_proof_count(), report.diff.files.len(), t.turns, format_duration_short(t.wall_ms), t.cost_usd, report.run_id)
}

pub fn load_walkthrough(conv_dir: &Path, run_id: &str) -> Result<WalkthroughReport> {
    validate_run_id(run_id)?;
    let reports_dir = conv_dir.join(REPORTS_SUBDIR);
    let dir = reports_dir.join(run_id);
    let evidence = dir.join(EVIDENCE_FILE);
    let meta = fs::symlink_metadata(&evidence).with_context(|| format!("walkthrough report '{run_id}' not found"))?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() { bail!("refusing non-regular evidence file for report '{run_id}'"); }
    let canon_root = fs::canonicalize(&reports_dir).with_context(|| format!("canonicalize {}", reports_dir.display()))?;
    let canon_evidence = fs::canonicalize(&evidence).with_context(|| format!("canonicalize {}", evidence.display()))?;
    if !canon_evidence.starts_with(&canon_root) { bail!("report '{run_id}' escapes reports directory"); }

    let mut report: WalkthroughReport = serde_json::from_slice(&read_regular_bounded(&canon_evidence, MAX_EVIDENCE_BYTES)?)
        .with_context(|| format!("parse {}", canon_evidence.display()))?;
    report.report_dir = dir.clone();
    report.markdown_path = dir.join(MARKDOWN_FILE);
    report.html_path = dir.join(HTML_FILE);
    report.evidence_path = evidence;
    Ok(report)
}

pub fn load_latest_walkthrough(conv_dir: &Path) -> Result<Option<WalkthroughReport>> {
    let latest_path = conv_dir.join(REPORTS_SUBDIR).join(LATEST_POINTER_FILE);
    if latest_path.is_file() {
        let raw = fs::read_to_string(&latest_path).with_context(|| format!("read {}", latest_path.display()))?;
        let ptr: LatestPointer = serde_json::from_str(&raw).with_context(|| format!("parse {}", latest_path.display()))?;
        return load_walkthrough(conv_dir, &ptr.run_id).map(Some);
    }
    let Some(newest) = list_walkthroughs(conv_dir)?.into_iter().next() else { return Ok(None); };
    load_walkthrough(conv_dir, &newest.run_id).map(Some)
}

pub fn list_walkthroughs(conv_dir: &Path) -> Result<Vec<WalkthroughIndexEntry>> {
    let reports_dir = conv_dir.join(REPORTS_SUBDIR);
    if !reports_dir.is_dir() { return Ok(Vec::new()); }
    let mut entries = Vec::new();
    for ent in fs::read_dir(&reports_dir).with_context(|| format!("read {}", reports_dir.display()))? {
        let ent = ent?;
        let Ok(name) = ent.file_name().into_string() else { continue };
        if validate_run_id(&name).is_err() || fs::symlink_metadata(ent.path()).is_ok_and(|m| m.file_type().is_symlink() || !m.is_dir()) { continue; }
        let Ok(report) = load_walkthrough(conv_dir, &name) else { continue };
        let goal_line = report.goal.split_whitespace().collect::<Vec<_>>().join(" ");
        entries.push(WalkthroughIndexEntry {
            run_id: report.run_id.clone(), created_at_ms: report.created_at_ms, created_at_iso: report.created_at_iso.clone(),
            verdict: report.verdict, goal_preview: truncate_chars(&goal_line, 100),
            probes_passed: report.probes_passed(), probes_total: report.probes.len(), visual_proofs: report.visual_proof_count(),
        });
    }
    entries.sort_by(|a, b| b.created_at_ms.cmp(&a.created_at_ms).then_with(|| b.run_id.cmp(&a.run_id)));
    Ok(entries)
}

fn read_regular_bounded(path: &Path, max_bytes: u64) -> Result<Vec<u8>> {
    let meta = fs::symlink_metadata(path).with_context(|| format!("inspect {}", path.display()))?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() { bail!("refusing non-regular file {}", path.display()); }
    if meta.len() > max_bytes { bail!("file {} exceeds {max_bytes} byte limit", path.display()); }
    let mut buf = Vec::with_capacity((meta.len() as usize).min(1024 * 1024));
    File::open(path).with_context(|| format!("open {}", path.display()))?.take(max_bytes.saturating_add(1)).read_to_end(&mut buf).with_context(|| format!("read {}", path.display()))?;
    if (buf.len() as u64) > max_bytes { bail!("file {} exceeded {max_bytes} byte limit", path.display()); }
    Ok(buf)
}

fn copy_proof_artifacts(report: &WalkthroughReport, dest_base: &Path) -> Result<()> {
    let Ok(canon_report_dir) = fs::canonicalize(&report.report_dir) else { return Ok(()); };
    let mut copied = HashSet::new();
    for artifact in report.probes.iter().flat_map(|p| &p.artifacts) {
        let clean_rel = safe_rel_path(Path::new(&artifact.rel_path))?;
        if !copied.insert(clean_rel.clone()) { continue; }
        let Ok(canon_src) = fs::canonicalize(report.report_dir.join(&clean_rel)) else { continue };
        if !canon_src.starts_with(&canon_report_dir) { bail!("proof artifact '{}' escapes report directory", artifact.rel_path); }
        let dst = dest_base.join(&clean_rel);
        atomic_write(&dst, &read_regular_bounded(&canon_src, MAX_VERIFIED_IMAGE_BYTES)?).with_context(|| format!("export proof {}", dst.display()))?;
    }
    Ok(())
}

fn atomic_stream_copy(src: &Path, dst: &Path) -> Result<()> {
    let meta = fs::symlink_metadata(src).with_context(|| format!("inspect {}", src.display()))?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() { bail!("refusing non-regular file {}", src.display()); }
    let parent = dst.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).with_context(|| format!("create export parent {}", parent.display()))?;
    let mut reader = File::open(src).with_context(|| format!("open {}", src.display()))?;
    let mut tmp = tempfile::NamedTempFile::new_in(parent).with_context(|| format!("create temp file in {}", parent.display()))?;
    std::io::copy(&mut reader, &mut tmp).with_context(|| format!("copy {} -> {}", src.display(), dst.display()))?;
    tmp.persist(dst).map_err(|e| anyhow::anyhow!("persist {}: {}", dst.display(), e.error))?;
    Ok(())
}

pub fn export_walkthrough(report: &WalkthroughReport, dest: &Path) -> Result<PathBuf> {
    let export_doc = |src: &Path, dst: &Path, render: fn(&WalkthroughReport) -> String| -> Result<()> {
        if src.is_file() { atomic_stream_copy(src, dst) } else { atomic_write(dst, render(report).as_bytes()) }
    };
    let ext = dest.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase);
    if !dest.is_dir() && ext.as_deref() == Some("html") {
        export_doc(&report.html_path, dest, render_walkthrough_html)?;
        return Ok(dest.to_path_buf());
    }
    if !dest.is_dir() && ext.as_deref() == Some("md") {
        export_doc(&report.markdown_path, dest, render_walkthrough_markdown)?;
        copy_proof_artifacts(report, dest.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new(".")))?;
        return Ok(dest.to_path_buf());
    }
    fs::create_dir_all(dest).with_context(|| format!("create export dir {}", dest.display()))?;
    export_doc(&report.html_path, &dest.join(HTML_FILE), render_walkthrough_html)?;
    export_doc(&report.markdown_path, &dest.join(MARKDOWN_FILE), render_walkthrough_markdown)?;
    save_json_atomic(&dest.join(EVIDENCE_FILE), report)?;
    copy_proof_artifacts(report, dest)?;
    Ok(dest.to_path_buf())
}

/// Runs final verification on the completed workspace across `probes` (with `redact_private = false`
/// so the user's proof bundle archives verified visual proofs and honest public/private counts) and
/// writes the Walkthrough report bundle strictly inside `<conv_dir>/reports/<run_id>/`.
#[allow(clippy::too_many_arguments)]
pub async fn finalize_run_walkthrough(
    cfg: &crate::config::MochiConfig, goal: String, summary: String, escalated: bool, failed: bool,
    probes: &[ProbeSpec], judge: Option<std::sync::Arc<dyn SubjectiveEvaluator>>, telemetry: RunTelemetrySnapshot,
) -> Result<WalkthroughReport> {
    let probes_dir = cfg.probes_dir();
    let probe_reports = if probes.is_empty() {
        Vec::new()
    } else {
        let runner = ProbeRunner::new(SpecCache::open(&cfg.cache_dir)?, &cfg.workspace_dir)
            .with_probes_dir(&probes_dir).with_tool_outputs_dir(cfg.tool_outputs_dir())
            .with_sandbox_enabled(cfg.sandbox_enabled).with_redact_private(false).with_skip_subjective(escalated || judge.is_none());
        runner.run_many(probes, if escalated { None } else { judge }, 4).await?.into_iter().map(|r| (None, r)).collect()
    };
    generate_and_save_walkthrough(WalkthroughInput {
        conv_dir: cfg.conversation_dir.clone(), workspace: cfg.workspace_dir.clone(),
        project_id: cfg.project_id.clone().unwrap_or_else(|| cfg.project_name.clone()),
        conversation_id: cfg.conversation_id.clone().unwrap_or_else(|| "default".into()),
        goal, summary, escalated, failed, probes: probe_reports, probes_dir: Some(probes_dir), telemetry, show_private_details: false,
    }).await
}

pub async fn verify_walkthrough_live(report: &WalkthroughReport, probes_dir: &Path, cache_dir: &Path, sandbox_enabled: bool) -> Result<LiveVerifyReport> {
    let runner = ProbeRunner::new(SpecCache::open(cache_dir)?, &report.workspace)
        .with_probes_dir(probes_dir).with_sandbox_enabled(sandbox_enabled).with_redact_private(false).with_skip_subjective(true);
    let (bin_dir, mut checks) = (cache_dir.join("probe_bins"), Vec::with_capacity(report.probes.len()));

    for recorded in &report.probes {
        let mk = |live_passed, source_hash_matched, missing, skipped_subjective, detail| LiveProbeCheck {
            name: recorded.name.clone(), recorded_passed: recorded.all_passed, live_passed, source_hash_matched, missing, skipped_subjective, detail,
        };
        if !is_safe_probe_slug(&recorded.name) { checks.push(mk(false, false, true, 0, format!("invalid probe name '{}'", recorded.name))); continue; }
        let probe_dir = probe_dir_for(probes_dir, &recorded.name);
        if !probe_dir.is_dir() || !probe_source_path_in(&probe_dir).is_file() {
            checks.push(mk(false, false, true, 0, format!("probe '{}' not found under {}", recorded.name, probes_dir.display())));
            continue;
        }
        let live_hash = hash_probe_source_file(probes_dir, &recorded.name)?;
        let hash_ok = matches!((&recorded.probe_source_hash, &live_hash), (Some(rec), Some(cur)) if rec == cur);
        let spec = match load_rust_probe_async_caged(probe_dir, bin_dir.clone(), None, sandbox_enabled).await {
            Ok(s) => s,
            Err(err) => { checks.push(mk(false, hash_ok, false, 0, format!("failed to load probe '{}': {err:#}", recorded.name))); continue; }
        };
        match runner.run(&spec, None).await {
            Ok(live) => {
                let (live_passed, skipped) = (live.all_passed(), live.outcomes.iter().filter(|o| o.skipped).count());
                let mut detail = if live_passed {
                    if skipped > 0 { format!("deterministic cases passed live ({skipped} subjective case(s) skipped — offline verify)") }
                    else { format!("all {} case(s) passed live", live.outcomes.len()) }
                } else if let Some(f) = live.outcomes.iter().find(|o| !o.passed) {
                    format!("case '{}' failed: {}", f.request_id, truncate_chars(&f.summary.replace('\n', " "), 180))
                } else if let Some(e) = &live.cleanup_error {
                    format!("cleanup failed: {}", truncate_chars(&e.replace('\n', " "), 180))
                } else { "probe did not pass live".into() };
                if !hash_ok { detail.push_str(" (probe.rs BLAKE3 hash mismatch)"); }
                checks.push(mk(live_passed, hash_ok, false, skipped, detail));
            }
            Err(err) => checks.push(mk(false, hash_ok, false, 0, format!("live probe execution error: {err:#}"))),
        }
    }

    let all_passed_now = !checks.is_empty() && checks.iter().all(|c| !c.missing && c.live_passed);
    let matches_report = !checks.is_empty() && checks.iter().all(|c| !c.missing && c.live_passed == c.recorded_passed && c.source_hash_matched);
    Ok(LiveVerifyReport { matches_report, all_passed_now, probes: checks })
}
