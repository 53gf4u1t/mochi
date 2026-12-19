use crate::{circuit::SpecifierAdjudicator, config::MochiConfig, executor::{ExecutorEvent, ExecutorLoop, ExecutorOutcome}, llm::LlmClient, probe::{ProbeSpec, SubjectiveEvaluator}, probe_hub::ProbeHub, sandbox::PermissionApprover, session::{SessionStore, sanitize_slug}};
use anyhow::{Context, Result, anyhow};
use std::{collections::HashMap, fs, path::{Path, PathBuf}, process::{Command, Stdio}, sync::{Arc, Mutex, OnceLock}};
use tokio::{sync::Semaphore, task::JoinSet};

const GIT_ID: [&str; 4] = ["-c", "user.name=Mochi", "-c", "user.email=mochi@local"];

#[derive(Debug, Clone)]
pub struct ProbeWorktreeResult { pub probe_name: String, pub branch: String, pub outcome: ExecutorOutcome, pub merged: bool, pub merge_conflict: Option<String> }
pub(crate) struct WorktreeGuard { pub(crate) repo_root: PathBuf, pub(crate) path: PathBuf, pub(crate) branch: Option<String>, pub(crate) keep_branch: bool, cleaned: bool }
impl WorktreeGuard {
    pub(crate) fn new(repo_root: PathBuf, path: PathBuf, branch: Option<String>) -> Self { Self { repo_root, path, branch, keep_branch: false, cleaned: false } }
    pub(crate) fn remove_now(&mut self) { if !self.cleaned { self.cleaned = true; cleanup_worktree_sync(&self.repo_root, &self.path, self.keep_branch, self.branch.as_deref()); } }
    pub(crate) async fn remove_now_async(&mut self) {
        if self.cleaned { return; }
        self.cleaned = true;
        let (rr, p, keep, br) = (self.repo_root.clone(), self.path.clone(), self.keep_branch, self.branch.clone());
        let _ = tokio::task::spawn_blocking(move || cleanup_worktree_sync(&rr, &p, keep, br.as_deref())).await;
    }
}
impl Drop for WorktreeGuard { fn drop(&mut self) { self.remove_now(); } }

fn repo_worktree_mutex(repo_root: &Path) -> Arc<Mutex<()>> {
    static LOCKS: OnceLock<Mutex<HashMap<PathBuf, Arc<Mutex<()>>>>> = OnceLock::new();
    let map = LOCKS.get_or_init(|| Mutex::new(HashMap::new()));
    let key = crate::sandbox::canonicalize_best_effort(repo_root);
    let mut g = map.lock().unwrap_or_else(|e| e.into_inner());
    if g.len() > 256 {
        g.retain(|_, mu| Arc::strong_count(mu) > 1);
    }
    Arc::clone(g.entry(key).or_insert_with(|| Arc::new(Mutex::new(()))))
}

/// Serializes git worktree metadata operations (`add`/`remove`/`prune`) per canonical `repo_root`
/// so concurrent Specifiers, Exploiters, FastPath, and parallel Executors never race on `.git/worktrees/` or `.git/*.lock`.
pub(crate) fn with_repo_worktree_lock<T>(repo_root: &Path, f: impl FnOnce() -> T) -> T {
    let mu = repo_worktree_mutex(repo_root);
    let _guard = mu.lock().unwrap_or_else(|e| e.into_inner());
    f()
}

pub(crate) fn git(repo: &Path) -> Command {
    let mut c = Command::new("git");
    c.arg("-C").arg(repo).args([
        "-c", "safe.directory=*",
        "-c", "commit.gpgsign=false",
        "-c", "tag.gpgsign=false",
        "-c", "core.hooksPath=/dev/null",
    ]);
    c
}
fn git_ok(repo: &Path, args: &[&str]) -> bool { git(repo).args(args).output().is_ok_and(|o| o.status.success()) }
fn git_cached_clean(repo: &Path) -> std::io::Result<bool> { Ok(git(repo).args(["diff", "--cached", "--quiet"]).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).status()?.success()) }
async fn git_blocking<T: Send + 'static>(label: &str, f: impl FnOnce() -> Result<T> + Send + 'static) -> Result<T> { tokio::task::spawn_blocking(f).await.with_context(|| format!("{label} panicked"))? }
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
pub type WorktreeEventCb = Arc<dyn Fn(&str, ExecutorEvent) + Send + Sync>;

pub fn is_git_workspace(workspace: &Path) -> bool { git_ok(workspace, &["rev-parse", "--verify", "HEAD"]) }
/// Probes whether the repository's `.git` common directory (and `worktrees/` + `refs/heads/` if present)
/// is writable by the current user so read-only / root-owned `.git` dirs fall back cleanly instead of
/// failing mid-run on `git worktree add`.
pub fn is_git_dir_writable(workspace: &Path) -> bool {
    let Ok(raw) = run_git(workspace, &["rev-parse", "--git-common-dir"]) else { return false; };
    let p = PathBuf::from(raw);
    let git_dir = if p.is_absolute() { p } else { workspace.join(p) };
    if !git_dir.is_dir() || tempfile::NamedTempFile::new_in(&git_dir).is_err() {
        return false;
    }
    for sub in ["worktrees", "refs/heads"] {
        let d = git_dir.join(sub);
        if d.exists() && tempfile::NamedTempFile::new_in(&d).is_err() {
            return false;
        }
    }
    true
}
pub fn is_git_working_tree_clean(workspace: &Path) -> bool {
    let (repo_root, _) = resolve_repo_root(workspace);
    let Ok(out) = git(&repo_root)
        .args(["status", "--porcelain", "--untracked-files=normal", "--", ".", ":(exclude).mochi", ":(exclude).spec_cache"])
        .output()
    else {
        return false;
    };
    out.status.success() && out.stdout.iter().all(u8::is_ascii_whitespace)
}
pub fn is_clean_git_workspace(workspace: &Path) -> bool {
    is_git_workspace(workspace) && is_git_working_tree_clean(workspace)
}
/// Unified worktree policy: isolate Executor in git worktree(s) for 1+ Probes whenever the workspace
/// is a clean, writable git repo, or when `force_worktree` is explicitly requested on a writable git repo.
/// Dirty git repos stay direct-workspace (even for 2+ Probes) unless `force_worktree` is true so uncommitted
/// user WIP is never dropped by branching off `HEAD` or committed by Merger.
pub fn should_use_worktrees(workspace: &Path, probe_count: usize, force_worktree: bool) -> bool {
    probe_count > 0
        && is_git_workspace(workspace)
        && is_git_dir_writable(workspace)
        && (force_worktree || is_git_working_tree_clean(workspace))
}
pub fn ensure_workspace_git_repo(workspace: &Path) -> Result<bool> {
    if !workspace.is_dir() || is_git_workspace(workspace) { return Ok(false); }
    let git_dir_existed = workspace.join(".git").exists();
    let created_git = !git_ok(workspace, &["rev-parse", "--is-inside-work-tree"]);
    if created_git {
        run_git(workspace, &["init", "-q"])?;
    }
    let rollback = || {
        if created_git && !git_dir_existed {
            let _ = fs::remove_dir_all(workspace.join(".git"));
        }
    };
    if let Err(e) = run_git(workspace, &["add", "-A", "--", ".", ":(exclude).mochi", ":(exclude).spec_cache"]) {
        rollback();
        return Err(e.context("git add failed while initializing workspace snapshot"));
    }
    let mut args = GIT_ID.to_vec();
    args.extend(["commit", "--no-verify", "-q"]);
    if git_cached_clean(workspace).unwrap_or(false) { args.push("--allow-empty"); }
    args.extend(["-m", "mochi: initial workspace snapshot"]);
    if let Err(e) = run_git(workspace, &args) {
        rollback();
        return Err(e.context("git commit failed while initializing workspace snapshot"));
    }
    Ok(true)
}
fn run_git_unlocked(repo: &Path, args: &[&str]) -> Result<String> {
    let out = git(repo).args(args).output().with_context(|| format!("git {args:?}"))?;
    if !out.status.success() { return Err(anyhow!("git {args:?} failed: {}", String::from_utf8_lossy(&out.stderr).trim())); }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}
pub(crate) fn run_git(repo: &Path, args: &[&str]) -> Result<String> {
    if args.first() == Some(&"worktree") {
        with_repo_worktree_lock(repo, || run_git_unlocked(repo, args))
    } else {
        run_git_unlocked(repo, args)
    }
}
pub(crate) fn stage_and_commit_if_dirty(wt: &Path, msg: &str) -> Result<()> {
    run_git(wt, &["add", "-A", "--", ".", ":(exclude).mochi", ":(exclude).spec_cache"])?;
    if !git_cached_clean(wt)? { let mut args = GIT_ID.to_vec(); args.extend(["commit", "--no-verify", "-m", msg]); run_git(wt, &args)?; }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub async fn run_parallel_worktrees(
    base_config: &MochiConfig, llm: Arc<dyn LlmClient>, probes: Vec<(Option<PathBuf>, ProbeSpec)>, evaluator: Option<Arc<dyn SubjectiveEvaluator>>,
    specifier: Arc<dyn SpecifierAdjudicator>, goal: &str, max_parallel: usize, approver: Option<Arc<dyn PermissionApprover>>, existing_hub: Option<Arc<ProbeHub>>,
    on_event: Option<WorktreeEventCb>,
) -> Result<Vec<ProbeWorktreeResult>> {
    let ws = base_config.workspace_dir.clone();
    let (repo_root, rel_subdir, is_git, init_err) = git_blocking("git repo check", move || {
        let init_err = ensure_workspace_git_repo(&ws).err().map(|e| format!("{e:#}"));
        let (r, rel) = resolve_repo_root(&ws);
        let ok = is_git_workspace(&r);
        Ok((r, rel, ok, init_err))
    }).await?;
    if !is_git {
        let detail = init_err.map(|e| format!(" ({e})")).unwrap_or_default();
        return Err(anyhow!("{} is not a git repository with a valid HEAD commit{detail}", repo_root.display()));
    }
    fs::create_dir_all(base_config.worktrees_dir())?;
    let (sem, pid) = (Arc::new(Semaphore::new(max_parallel.max(1))), std::process::id());
    let conv_tag = sanitize_slug(base_config.conversation_id.as_deref().unwrap_or("local"));
    let conv_short = &conv_tag[..conv_tag.len().min(12)];
    let mut all_specs: Vec<ProbeSpec> = probes.iter().map(|(_, p)| p.clone()).collect();
    let all_ro_paths: Vec<PathBuf> = probes.iter().filter_map(|(p, _)| p.clone()).collect();
    let pairs: Vec<(PathBuf, ProbeSpec)> = probes.iter().filter_map(|(p, s)| p.as_ref().map(|pp| (pp.clone(), s.clone()))).collect();
    let probe_hub = existing_hub.or_else(|| (!pairs.is_empty() && base_config.max_hardening_rounds > 0).then(|| ProbeHub::spawn_all(base_config.clone(), Arc::clone(&llm), &pairs)));
    type WorktreeTaskOut = (usize, Result<(WorktreeGuard, ProbeSpec, ExecutorOutcome)>);
    let mut set: JoinSet<WorktreeTaskOut> = JoinSet::new();
    for (idx, (ro_path, probe)) in probes.into_iter().enumerate() {
        let slug = sanitize_slug(&probe.name);
        let (branch, wt_path) = (format!("mochi/wip-{conv_short}-{slug}"), base_config.worktrees_dir().join(format!("{slug}-{pid}-{idx}")));
        let (rr, br, wt_str) = (repo_root.clone(), branch.clone(), wt_path.to_string_lossy().to_string());
        git_blocking("git worktree add", move || {
            with_repo_worktree_lock(&rr, || {
                if git_ok(&rr, &["rev-parse", "--verify", &format!("refs/heads/{br}")]) {
                    run_git_unlocked(&rr, &["worktree", "add", &wt_str, &br])
                } else {
                    run_git_unlocked(&rr, &["worktree", "add", "-b", &br, &wt_str, "HEAD"])
                }
            })
        }).await?;
        let guard = WorktreeGuard::new(repo_root.clone(), wt_path.clone(), Some(branch));
        let mut wt_cfg = base_config.clone();
        wt_cfg.workspace_dir = if rel_subdir.as_os_str().is_empty() { wt_path } else { wt_path.join(&rel_subdir) };
        wt_cfg.executor_transcript_override = Some(base_config.executor_thread_transcript_path(&probe.name));
        if let Some(pid) = &base_config.project_id && let Some(cid) = &base_config.conversation_id && let Some(store) = SessionStore::from_project_data_dir(&base_config.project_data_dir) {
            let _ = store.register_subconversation(pid, cid, &format!("executor:{}", probe.name), "executor", &format!("subconversations/executors/{slug}.jsonl"));
        }
        let (llm_c, eval_c, spec_c, app_c, goal_c, perm_sem, hub_c, orig_ws, ev_cb) = (Arc::clone(&llm), evaluator.clone(), Arc::clone(&specifier), approver.clone(), goal.to_string(), Arc::clone(&sem), probe_hub.clone(), base_config.workspace_dir.clone(), on_event.clone());
        set.spawn(async move {
            let _permit = perm_sem.acquire_owned().await.expect("semaphore open");
            let res = async {
                let mut exec = ExecutorLoop::new(&wt_cfg, llm_c.as_ref(), vec![probe.clone()], eval_c, spec_c.as_ref())
                    .with_hidden_repo_root(orig_ws)
                    .with_web_research(Arc::clone(&llm_c));
                if let Some(app) = app_c { exec = exec.with_approver(app); }
                if let Some(p) = ro_path { exec = exec.with_readonly_probe_paths(vec![p]); }
                if let Some(h) = hub_c { exec = exec.with_probe_hub(h); }
                let pname_ev = probe.name.clone();
                let outcome = exec.run(&goal_c, &mut |ev| if let Some(cb) = &ev_cb { cb(&pname_ev, ev); }).await?;
                let msg = match &outcome {
                    ExecutorOutcome::Done { .. } => format!("mochi: complete probe {}", probe.name),
                    ExecutorOutcome::EscalatedToUser { .. } => format!("mochi: wip escalation pause on {}", probe.name),
                    ExecutorOutcome::MaxTurnsReached { .. } => format!("mochi: wip max_turns pause on {}", probe.name),
                };
                let gp = guard.path.clone();
                git_blocking("git commit", move || stage_and_commit_if_dirty(&gp, &msg)).await?;
                Ok((guard, probe, outcome))
            }.await;
            (idx, res)
        });
    }
    let (mut completed, mut errors) = (Vec::new(), Vec::new());
    while let Some(joined) = set.join_next().await {
        match joined { Ok((idx, Ok(v))) => completed.push((idx, v.0, v.1, v.2)), Ok((_, Err(e))) => errors.push(format!("{e:#}")), Err(e) => errors.push(format!("worktree executor task panicked: {e}")) }
    }
    if !errors.is_empty() { for (_, mut g, _, _) in completed { g.remove_now_async().await; } return Err(anyhow!("Parallel worktree executor failure:\n- {}", errors.join("\n- "))); }
    completed.sort_by_key(|c| c.0);
    let mut results = Vec::with_capacity(completed.len());
    for (_, mut guard, probe, outcome) in completed {
        let (mut merged, mut merge_conflict, br) = (false, None, guard.branch.clone().unwrap_or_default());
        match &outcome {
            ExecutorOutcome::Done { .. } => {
                let (rr, br_c) = (repo_root.clone(), br.clone());
                let merge_out = git_blocking("git merge", move || {
                    let _auth = crate::shell::begin_authorized_write(&rr);
                    let out = git(&rr).args(GIT_ID).args(["merge", "--no-verify", "--no-ff", "--no-edit", &br_c]).output()?;
                    if !out.status.success() { let _ = run_git(&rr, &["merge", "--abort"]); }
                    Ok(out)
                }).await?;
                if merge_out.status.success() { merged = true; } else {
                    guard.keep_branch = true;
                    merge_conflict = Some(format!("branch '{br}' preserved; {}", format!("{}\n{}", String::from_utf8_lossy(&merge_out.stdout), String::from_utf8_lossy(&merge_out.stderr)).trim()));
                }
            }
            ExecutorOutcome::EscalatedToUser { .. } | ExecutorOutcome::MaxTurnsReached { .. } => guard.keep_branch = true,
        }
        guard.remove_now_async().await;
        results.push(ProbeWorktreeResult { probe_name: probe.name, branch: br, outcome, merged, merge_conflict });
    }
    if let Some(hub) = &probe_hub { for s in &mut all_specs { if let Some(latest) = hub.latest_spec(&s.name) { *s = latest; } } }
    crate::worktree_merge::reconcile_merged_worktrees(base_config, &repo_root, llm, all_specs, all_ro_paths, evaluator, specifier, approver, probe_hub, goal, &mut results).await?;
    Ok(results)
}
