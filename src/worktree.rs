//! Isolated `git worktree` primitives and cross-Probe Merger reconciliation shared by `ExecutorPool` and baseline Probe verification.

use crate::{
    cache::SpecCache, clone::JudgeEscalation, config::MochiConfig,
    executor::{ExecutorLoop, ExecutorOutcome}, llm::LlmClient,
    probe::{ProbeSpec, SubjectiveEvaluator}, probe_runner::ProbeRunner,
    sandbox::PermissionApprover, session::{SessionStore, sanitize_slug},
};
use anyhow::{Context, Result, anyhow};
use std::{collections::HashMap, fmt::Write as _, fs, path::{Path, PathBuf}, process::{Command, Stdio}, sync::{Arc, Mutex, OnceLock}};

const GIT_ID: [&str; 4] = ["-c", "user.name=Mochi", "-c", "user.email=mochi@local"];

pub(crate) struct WorktreeGuard {
    pub(crate) repo_root: PathBuf, pub(crate) path: PathBuf, pub(crate) branch: Option<String>,
    pub(crate) keep_branch: bool, cleaned: bool,
}

impl WorktreeGuard {
    pub(crate) fn new(repo_root: PathBuf, path: PathBuf, branch: Option<String>) -> Self {
        Self { repo_root, path, branch, keep_branch: false, cleaned: false }
    }
    pub(crate) fn remove_now(&mut self) {
        if !self.cleaned { self.cleaned = true; cleanup_worktree_sync(&self.repo_root, &self.path, self.keep_branch, self.branch.as_deref()); }
    }
    pub(crate) async fn remove_now_async(&mut self) {
        if self.cleaned { return; }
        self.cleaned = true;
        let (rr, p, keep, br) = (self.repo_root.clone(), self.path.clone(), self.keep_branch, self.branch.clone());
        let _ = tokio::task::spawn_blocking(move || cleanup_worktree_sync(&rr, &p, keep, br.as_deref())).await;
    }
}
impl Drop for WorktreeGuard { fn drop(&mut self) { self.remove_now(); } }

pub(crate) struct AllocatedWorktree { pub guard: WorktreeGuard, pub workspace_dir: PathBuf, pub repo_root: PathBuf, pub branch: String }

fn repo_worktree_mutex(repo_root: &Path) -> Arc<Mutex<()>> {
    static LOCKS: OnceLock<Mutex<HashMap<PathBuf, Arc<Mutex<()>>>>> = OnceLock::new();
    let map = LOCKS.get_or_init(|| Mutex::new(HashMap::new()));
    let key = crate::sandbox::canonicalize_best_effort(repo_root);
    let mut g = map.lock().unwrap_or_else(|e| e.into_inner());
    if g.len() > 256 { g.retain(|_, mu| Arc::strong_count(mu) > 1); }
    Arc::clone(g.entry(key).or_insert_with(|| Arc::new(Mutex::new(()))))
}

/// Serializes git worktree and merge metadata operations per canonical `repo_root` so concurrent
/// baseline verifications and parallel Executors never race on `.git/worktrees/` or `.git/*.lock`.
pub(crate) fn with_repo_worktree_lock<T>(repo_root: &Path, f: impl FnOnce() -> T) -> T {
    let mu = repo_worktree_mutex(repo_root);
    let _guard = mu.lock().unwrap_or_else(|e| e.into_inner());
    f()
}

pub(crate) fn git(repo: &Path) -> Command {
    let mut c = Command::new("git");
    c.arg("-C").arg(repo).args(["-c", "safe.directory=*", "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false", "-c", "core.hooksPath=/dev/null"]);
    c
}
fn git_ok(repo: &Path, args: &[&str]) -> bool { git(repo).args(args).output().is_ok_and(|o| o.status.success()) }
fn git_cached_clean(repo: &Path) -> std::io::Result<bool> {
    Ok(git(repo).args(["diff", "--cached", "--quiet"]).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).status()?.success())
}
pub(crate) async fn git_blocking<T: Send + 'static>(label: &str, f: impl FnOnce() -> Result<T> + Send + 'static) -> Result<T> {
    tokio::task::spawn_blocking(f).await.with_context(|| format!("{label} panicked"))?
}

fn cleanup_worktree_sync(repo_root: &Path, path: &Path, keep_branch: bool, branch: Option<&str>) {
    with_repo_worktree_lock(repo_root, || {
        let _ = git(repo_root).args(["worktree", "remove", "--force"]).arg(path).output();
        let _ = git(repo_root).args(["worktree", "prune"]).output();
        if !keep_branch && let Some(br) = branch { let _ = git(repo_root).args(["branch", "-D", br]).output(); }
    });
}

pub(crate) fn resolve_repo_root(workspace: &Path) -> (PathBuf, PathBuf) {
    let git_top = run_git(workspace, &["rev-parse", "--show-toplevel"]).map(|s| PathBuf::from(s.trim())).unwrap_or_else(|_| workspace.to_path_buf());
    let repo_root = fs::canonicalize(&git_top).unwrap_or(git_top);
    let rel = fs::canonicalize(workspace).unwrap_or_else(|_| workspace.to_path_buf()).strip_prefix(&repo_root).unwrap_or(Path::new("")).to_path_buf();
    (repo_root, rel)
}

pub fn is_git_workspace(workspace: &Path) -> bool { git_ok(workspace, &["rev-parse", "--verify", "HEAD"]) }

pub fn is_git_dir_writable(workspace: &Path) -> bool {
    let Ok(raw) = run_git(workspace, &["rev-parse", "--git-common-dir"]) else { return false; };
    let p = PathBuf::from(raw);
    let git_dir = if p.is_absolute() { p } else { workspace.join(p) };
    if !git_dir.is_dir() || tempfile::NamedTempFile::new_in(&git_dir).is_err() { return false; }
    ["worktrees", "refs/heads"].iter().all(|sub| { let d = git_dir.join(sub); !d.exists() || tempfile::NamedTempFile::new_in(&d).is_ok() })
}

pub fn is_git_working_tree_clean(workspace: &Path) -> bool {
    let (repo_root, _) = resolve_repo_root(workspace);
    let Ok(out) = git(&repo_root).args(["status", "--porcelain", "--untracked-files=normal", "--", ".", ":(exclude).mochi", ":(exclude).spec_cache"]).output() else { return false; };
    out.status.success() && out.stdout.iter().all(u8::is_ascii_whitespace)
}

pub fn is_clean_git_workspace(workspace: &Path) -> bool { is_git_workspace(workspace) && is_git_working_tree_clean(workspace) }

/// Isolate Executor in git worktree(s) whenever the workspace is a clean, writable git repo
/// (or when `force_worktree` is set on a writable git repo). Dirty repos stay direct-workspace
/// so uncommitted user WIP is never dropped by branching off `HEAD`.
pub fn should_use_worktrees(workspace: &Path, probe_count: usize, force_worktree: bool) -> bool {
    probe_count > 0 && is_git_workspace(workspace) && is_git_dir_writable(workspace) && (force_worktree || is_git_working_tree_clean(workspace))
}

pub fn ensure_workspace_git_repo(workspace: &Path) -> Result<bool> {
    if !workspace.is_dir() || is_git_workspace(workspace) { return Ok(false); }
    let git_dir_existed = workspace.join(".git").exists();
    let created_git = !git_ok(workspace, &["rev-parse", "--is-inside-work-tree"]);
    if created_git { run_git(workspace, &["init", "-q"])?; }
    let rollback = || { if created_git && !git_dir_existed { let _ = fs::remove_dir_all(workspace.join(".git")); } };
    if let Err(e) = run_git(workspace, &["add", "-A", "--", ".", ":(exclude).mochi", ":(exclude).spec_cache"]) {
        rollback(); return Err(e.context("git add failed while initializing workspace snapshot"));
    }
    let mut args = GIT_ID.to_vec();
    args.extend(["commit", "--no-verify", "-q"]);
    if git_cached_clean(workspace).unwrap_or(false) { args.push("--allow-empty"); }
    args.extend(["-m", "mochi: initial workspace snapshot"]);
    if let Err(e) = run_git(workspace, &args) {
        rollback(); return Err(e.context("git commit failed while initializing workspace snapshot"));
    }
    Ok(true)
}

fn run_git_unlocked(repo: &Path, args: &[&str]) -> Result<String> {
    let out = git(repo).args(args).output().with_context(|| format!("git {args:?}"))?;
    if !out.status.success() { return Err(anyhow!("git {args:?} failed: {}", String::from_utf8_lossy(&out.stderr).trim())); }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

pub(crate) fn run_git(repo: &Path, args: &[&str]) -> Result<String> {
    if args.first() == Some(&"worktree") { with_repo_worktree_lock(repo, || run_git_unlocked(repo, args)) }
    else { run_git_unlocked(repo, args) }
}

pub(crate) fn stage_and_commit_if_dirty(wt: &Path, msg: &str) -> Result<()> {
    run_git(wt, &["add", "-A", "--", ".", ":(exclude).mochi", ":(exclude).spec_cache"])?;
    if !git_cached_clean(wt)? {
        let mut args = GIT_ID.to_vec();
        args.extend(["commit", "--no-verify", "-m", msg]);
        run_git(wt, &args)?;
    }
    Ok(())
}

/// Allocates (or re-attaches) a dedicated git worktree for `probe_name`.
pub(crate) async fn allocate_probe_worktree(base_config: &MochiConfig, probe_name: &str, seq: usize) -> Result<AllocatedWorktree> {
    fs::create_dir_all(base_config.worktrees_dir())?;
    let ws = base_config.workspace_dir.clone();
    let (repo_root, rel_subdir) = git_blocking("resolve repo root", move || Ok(resolve_repo_root(&ws))).await?;
    let conv_tag = sanitize_slug(base_config.conversation_id.as_deref().unwrap_or("local"));
    let (conv_short, slug) = (&conv_tag[..conv_tag.len().min(12)], sanitize_slug(probe_name));
    let branch = format!("mochi/wip-{conv_short}-{slug}");
    let wt_path = base_config.worktrees_dir().join(format!("{slug}-{}-{seq}", std::process::id()));
    let (rr, br, wt_str) = (repo_root.clone(), branch.clone(), wt_path.to_string_lossy().to_string());
    git_blocking("git worktree add", move || {
        with_repo_worktree_lock(&rr, || {
            let _ = git(&rr).args(["worktree", "prune"]).output();
            if git_ok(&rr, &["rev-parse", "--verify", &format!("refs/heads/{br}")]) { run_git_unlocked(&rr, &["worktree", "add", &wt_str, &br]) }
            else { run_git_unlocked(&rr, &["worktree", "add", "-b", &br, &wt_str, "HEAD"]) }
        })
    }).await?;
    let workspace_dir = if rel_subdir.as_os_str().is_empty() { wt_path.clone() } else { wt_path.join(&rel_subdir) };
    let guard = WorktreeGuard::new(repo_root.clone(), wt_path, Some(branch.clone()));
    Ok(AllocatedWorktree { guard, workspace_dir, repo_root, branch })
}

/// Attempts a serialized clean `--no-ff` merge of `branch` into `repo_root`.
/// On conflict, aborts the merge cleanly and returns `Ok(Err(conflict_details))`.
pub(crate) async fn try_merge_branch_clean(repo_root: PathBuf, branch: String) -> Result<std::result::Result<(), String>> {
    git_blocking("git merge", move || {
        with_repo_worktree_lock(&repo_root, || {
            let _auth = crate::shell::begin_authorized_write(&repo_root);
            let out = git(&repo_root).args(GIT_ID).args(["merge", "--no-verify", "--no-ff", "--no-edit", &branch]).output()?;
            if out.status.success() { return Ok(Ok(())); }
            let _ = run_git_unlocked(&repo_root, &["merge", "--abort"]);
            Ok(Err(format!("branch '{branch}' preserved; {}", format!("{}\n{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)).trim())))
        })
    }).await
}

pub(crate) async fn delete_branch_async(repo_root: PathBuf, branch: String) {
    let _ = git_blocking("git branch -D", move || {
        with_repo_worktree_lock(&repo_root, || { let _ = git(&repo_root).args(["branch", "-D", &branch]).output(); Ok(()) })
    }).await;
}

#[derive(Debug, Clone)]
pub enum ReconcileOutcome { AllPassed, Escalated(JudgeEscalation), Unresolved(String) }

#[allow(clippy::too_many_arguments)]
pub async fn reconcile_merged_worktrees(
    base_config: &MochiConfig, repo_root: Option<&Path>, llm: Arc<dyn LlmClient>,
    all_specs: Vec<ProbeSpec>, all_ro_paths: Vec<PathBuf>,
    evaluator: Option<Arc<dyn SubjectiveEvaluator>>, approver: Option<Arc<dyn PermissionApprover>>,
    goal: &str, conflicted_branches: Vec<(String, String)>,
) -> Result<ReconcileOutcome> {
    let mut post_merge_failures = Vec::new();
    if conflicted_branches.is_empty() {
        if all_specs.is_empty() || all_specs.iter().all(|s| s.requests.is_empty()) { return Ok(ReconcileOutcome::AllPassed); }
        let runner = ProbeRunner::new(SpecCache::open(&base_config.cache_dir)?, &base_config.workspace_dir)
            .with_probes_dir(base_config.probes_dir()).with_tool_outputs_dir(base_config.tool_outputs_dir())
            .with_sandbox_enabled(base_config.sandbox_enabled);
        match runner.run_many(&all_specs, evaluator.clone(), 4).await {
            Ok(reps) => for r in reps { if !r.all_passed() { post_merge_failures.push(r.format_summary()); } },
            Err(e) => post_merge_failures.push(format!("post-merge probe check error: {e:#}")),
        }
        if post_merge_failures.is_empty() { return Ok(ReconcileOutcome::AllPassed); }
    }

    let mut merger_cfg = base_config.clone();
    merger_cfg.executor_transcript_override = Some(base_config.executor_thread_transcript_path("merger"));
    if let (Some(pid), Some(cid)) = (&base_config.project_id, &base_config.conversation_id)
        && let Some(store) = SessionStore::from_project_data_dir(&base_config.project_data_dir)
    {
        let _ = store.register_subconversation(pid, cid, "executor:merger", "executor", "subconversations/executors/merger.jsonl");
    }

    let mut prompt = format!("Reconcile merged Probe worktree outputs on `{}`.\nGoal: {goal}\n", base_config.workspace_dir.display());
    if !conflicted_branches.is_empty() {
        prompt.push_str("Unmerged branches with git conflicts (merge each into current branch, resolve conflicts preserving all features):\n");
        for (br, detail) in &conflicted_branches { let _ = writeln!(prompt, "- branch `{br}`: {detail}"); }
    }
    if !post_merge_failures.is_empty() {
        prompt.push_str("Cross-Probe verification failures on merged workspace:\n");
        for f in &post_merge_failures { let _ = writeln!(prompt, "{f}"); }
    }
    prompt.push_str("Verify 100% of Probes pass together via `mochi probe run`, then call `done`.");

    let mut exec = ExecutorLoop::new(&merger_cfg, llm.as_ref(), all_specs, evaluator)
        .with_probe_name("merger").with_web_research(Arc::clone(&llm)).with_readonly_probe_paths(all_ro_paths);
    if let Some(app) = approver { exec = exec.with_approver(app); }

    match exec.run(&prompt, &mut |_| {}).await? {
        ExecutorOutcome::Passed { .. } => {
            if let Some(rr) = repo_root {
                let (rr_owned, branches) = (rr.to_path_buf(), conflicted_branches.into_iter().map(|(br, _)| br).collect::<Vec<_>>());
                git_blocking("commit reconciled worktrees", move || {
                    with_repo_worktree_lock(&rr_owned, || {
                        let _auth = crate::shell::begin_authorized_write(&rr_owned);
                        stage_and_commit_if_dirty(&rr_owned, "mochi: reconcile merged probe branches")?;
                        for br in branches { let _ = run_git(&rr_owned, &["branch", "-D", &br]); }
                        Ok(())
                    })
                }).await?;
            }
            Ok(ReconcileOutcome::AllPassed)
        }
        ExecutorOutcome::EscalatedToUser { escalation, .. } => Ok(ReconcileOutcome::Escalated(escalation)),
        ExecutorOutcome::Blocked { message, .. } => Ok(ReconcileOutcome::Unresolved(message)),
        ExecutorOutcome::MaxTurnsReached { turns } => Ok(ReconcileOutcome::Unresolved(format!("merger reached max turns ({turns})"))),
    }
}
