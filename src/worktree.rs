use crate::circuit::SpecifierAdjudicator;
use crate::config::MochiConfig;
use crate::executor::{ExecutorLoop, ExecutorOutcome};
use crate::probe_hub::ProbeHub;
use crate::llm::LlmClient;
use crate::probe::{ProbeSpec, SubjectiveEvaluator};
use crate::sandbox::PermissionApprover;
use crate::session::{SessionStore, sanitize_slug};
use anyhow::{Context, Result, anyhow};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

#[derive(Debug, Clone)]
pub struct ProbeWorktreeResult {
    pub probe_name: String,
    pub branch: String,
    pub outcome: ExecutorOutcome,
    pub merged: bool,
    pub merge_conflict: Option<String>,
}

pub(crate) struct WorktreeGuard {
    pub(crate) repo_root: PathBuf,
    pub(crate) path: PathBuf,
    pub(crate) branch: Option<String>,
    pub(crate) keep_branch: bool,
    cleaned: bool,
}

impl WorktreeGuard {
    pub(crate) fn new(repo_root: PathBuf, path: PathBuf, branch: Option<String>) -> Self {
        Self { repo_root, path, branch, keep_branch: false, cleaned: false }
    }
    pub(crate) fn remove_now(&mut self) {
        if self.cleaned { return; }
        self.cleaned = true;
        cleanup_worktree_sync(&self.repo_root, &self.path, self.keep_branch, self.branch.as_deref());
    }
    pub(crate) async fn remove_now_async(&mut self) {
        if self.cleaned { return; }
        self.cleaned = true;
        let (rr, p, keep, br) = (self.repo_root.clone(), self.path.clone(), self.keep_branch, self.branch.clone());
        let _ = tokio::task::spawn_blocking(move || cleanup_worktree_sync(&rr, &p, keep, br.as_deref())).await;
    }
}

fn cleanup_worktree_sync(repo_root: &Path, path: &Path, keep_branch: bool, branch: Option<&str>) {
    let _ = Command::new("git").arg("-C").arg(repo_root).args(["worktree", "remove", "--force"]).arg(path).output();
    let _ = Command::new("git").arg("-C").arg(repo_root).args(["worktree", "prune"]).output();
    if !keep_branch && let Some(br) = branch {
        let _ = Command::new("git").arg("-C").arg(repo_root).args(["branch", "-D", br]).output();
    }
}

impl Drop for WorktreeGuard { fn drop(&mut self) { self.remove_now(); } }

pub(crate) fn resolve_repo_root(workspace: &Path) -> (PathBuf, PathBuf) {
    let git_top = run_git(workspace, &["rev-parse", "--show-toplevel"]).map(|s| PathBuf::from(s.trim())).unwrap_or_else(|_| workspace.to_path_buf());
    let repo_root = fs::canonicalize(&git_top).unwrap_or(git_top);
    let ws_canon = fs::canonicalize(workspace).unwrap_or_else(|_| workspace.to_path_buf());
    let rel = ws_canon.strip_prefix(&repo_root).unwrap_or(Path::new("")).to_path_buf();
    (repo_root, rel)
}

pub fn is_git_workspace(workspace: &Path) -> bool {
    Command::new("git")
        .arg("-C")
        .arg(workspace)
        .args(["rev-parse", "--verify", "HEAD"])
        .output()
        .is_ok_and(|o| o.status.success())
}

/// Ensures `workspace` is inside a git repository with a valid `HEAD` commit so parallel worktree
/// Executors, Fast-Path branches, and Exploiter CoW sandboxes work out of the box.
/// - If already inside a git repo with a valid `HEAD`: does nothing (`Ok(false)`).
/// - If not a git repo: runs `git init -q` in `workspace` and creates an initial commit (using
///   `--allow-empty` when empty) without requiring global git user config.
/// - If a git repo exists with unborn `HEAD` (0 commits): creates the initial commit (`Ok(true)`).
pub fn ensure_workspace_git_repo(workspace: &Path) -> Result<bool> {
    if !workspace.is_dir() {
        return Ok(false);
    }
    if is_git_workspace(workspace) {
        return Ok(false);
    }
    let inside = Command::new("git")
        .arg("-C")
        .arg(workspace)
        .args(["rev-parse", "--is-inside-work-tree"])
        .output()
        .is_ok_and(|o| o.status.success());
    if !inside {
        run_git(workspace, &["init", "-q"])?;
    }
    let _ = run_git(
        workspace,
        &["add", "-A", "--", ".", ":(exclude).mochi", ":(exclude).spec_cache"],
    );
    let has_staged = !Command::new("git")
        .arg("-C")
        .arg(workspace)
        .args(["diff", "--cached", "--quiet"])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|s| s.success());
    if has_staged {
        run_git(
            workspace,
            &[
                "-c",
                "user.name=Mochi",
                "-c",
                "user.email=mochi@local",
                "commit",
                "-q",
                "-m",
                "mochi: initial workspace snapshot",
            ],
        )?;
    } else {
        run_git(
            workspace,
            &[
                "-c",
                "user.name=Mochi",
                "-c",
                "user.email=mochi@local",
                "commit",
                "-q",
                "--allow-empty",
                "-m",
                "mochi: initial workspace snapshot",
            ],
        )?;
    }
    Ok(true)
}

pub(crate) fn run_git(repo: &Path, args: &[&str]) -> Result<String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(args)
        .output()
        .with_context(|| format!("git {:?}", args))?;
    if !out.status.success() {
        return Err(anyhow!(
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn branch_exists(repo: &Path, branch: &str) -> bool {
    Command::new("git").arg("-C").arg(repo).args(["rev-parse", "--verify", &format!("refs/heads/{branch}")]).output().is_ok_and(|o| o.status.success())
}

pub(crate) fn stage_and_commit_if_dirty(wt: &Path, msg: &str) -> Result<()> {
    run_git(wt, &["add", "-A", "--", ".", ":(exclude).mochi", ":(exclude).spec_cache"])?;
    let dirty = !Command::new("git").arg("-C").arg(wt).args(["diff", "--cached", "--quiet"])
        .stdin(std::process::Stdio::null()).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null())
        .status()?.success();
    if dirty { run_git(wt, &["-c", "user.name=Mochi", "-c", "user.email=mochi@local", "commit", "-m", msg])?; }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub async fn run_probes_in_parallel_worktrees(
    base_config: &MochiConfig, llm: Arc<dyn LlmClient>, probes: Vec<(Option<PathBuf>, ProbeSpec)>,
    evaluator: Option<Arc<dyn SubjectiveEvaluator>>, specifier: Arc<dyn SpecifierAdjudicator>,
    goal: &str, max_parallel: usize, approver: Option<Arc<dyn PermissionApprover>>,
) -> Result<Vec<ProbeWorktreeResult>> {
    run_probes_in_parallel_worktrees_with_hub(base_config, llm, probes, evaluator, specifier, goal, max_parallel, approver, None).await
}

#[allow(clippy::too_many_arguments)]
pub async fn run_probes_in_parallel_worktrees_with_hub(
    base_config: &MochiConfig, llm: Arc<dyn LlmClient>, probes: Vec<(Option<PathBuf>, ProbeSpec)>,
    evaluator: Option<Arc<dyn SubjectiveEvaluator>>, specifier: Arc<dyn SpecifierAdjudicator>,
    goal: &str, max_parallel: usize, approver: Option<Arc<dyn PermissionApprover>>,
    existing_hub: Option<Arc<ProbeHub>>,
) -> Result<Vec<ProbeWorktreeResult>> {
    let ws_clone = base_config.workspace_dir.clone();
    let (repo_root, rel_subdir, is_git) = tokio::task::spawn_blocking(move || {
        let _ = ensure_workspace_git_repo(&ws_clone);
        let (r, rel) = resolve_repo_root(&ws_clone);
        let ok = is_git_workspace(&r);
        (r, rel, ok)
    }).await.context("git repo check panicked")?;
    if !is_git {
        return Err(anyhow!("{} is not a git repository with a valid HEAD commit", repo_root.display()));
    }
    fs::create_dir_all(base_config.worktrees_dir())?;
    let sem = Arc::new(Semaphore::new(max_parallel.max(1)));
    let pid = std::process::id();
    let conv_tag = sanitize_slug(base_config.conversation_id.as_deref().unwrap_or("local"));
    let conv_short = &conv_tag[..conv_tag.len().min(12)];
    type WorktreeJob = (usize, Result<(WorktreeGuard, ProbeSpec, ExecutorOutcome)>);
    let mut all_specs: Vec<ProbeSpec> = probes.iter().map(|(_, p)| p.clone()).collect();
    let all_ro_paths: Vec<PathBuf> = probes.iter().filter_map(|(p, _)| p.clone()).collect();
    let pairs: Vec<(PathBuf, ProbeSpec)> = probes.iter().filter_map(|(p, s)| p.as_ref().map(|pp| (pp.clone(), s.clone()))).collect();
    let probe_hub = existing_hub.or_else(|| (!pairs.is_empty() && base_config.max_hardening_rounds > 0)
        .then(|| ProbeHub::spawn_all(base_config.clone(), Arc::clone(&llm), &pairs)));
    let mut set: JoinSet<WorktreeJob> = JoinSet::new();

    for (idx, (ro_path, probe)) in probes.into_iter().enumerate() {
        let slug = sanitize_slug(&probe.name);
        let branch = format!("mochi/wip-{conv_short}-{slug}");
        let wt_path = base_config.worktrees_dir().join(format!("{slug}-{pid}-{idx}"));
        {
            let (rr, br, wt_str) = (repo_root.clone(), branch.clone(), wt_path.to_string_lossy().to_string());
            tokio::task::spawn_blocking(move || {
                if branch_exists(&rr, &br) {
                    run_git(&rr, &["worktree", "add", &wt_str, &br])
                } else {
                    run_git(&rr, &["worktree", "add", "-b", &br, &wt_str, "HEAD"])
                }
            }).await.context("git worktree add panicked")??;
        }
        let guard = WorktreeGuard::new(repo_root.clone(), wt_path.clone(), Some(branch));

        let mut wt_cfg = base_config.clone();
        wt_cfg.workspace_dir = if rel_subdir.as_os_str().is_empty() { wt_path.clone() } else { wt_path.join(&rel_subdir) };
        wt_cfg.state_dir = wt_path.join(".mochi");
        wt_cfg.executor_transcript_override = Some(base_config.executor_thread_transcript_path(&probe.name));
        if let Some(pid) = &base_config.project_id && let Some(cid) = &base_config.conversation_id
            && let Some(store) = SessionStore::from_project_data_dir(&base_config.project_data_dir)
        {
            let _ = store.register_subconversation(
                pid, cid, &format!("executor:{}", probe.name), "executor",
                &format!("subconversations/executors/{}.jsonl", sanitize_slug(&probe.name)),
            );
        }
        let llm_c = Arc::clone(&llm);
        let eval_c = evaluator.clone();
        let spec_c = Arc::clone(&specifier);
        let app_c = approver.clone();
        let goal_c = goal.to_string();
        let perm_sem = Arc::clone(&sem);
        let hub_c = probe_hub.clone();

        set.spawn(async move {
            let _permit = perm_sem.acquire_owned().await.expect("semaphore open");
            let res = async {
                let mut exec = ExecutorLoop::new(&wt_cfg, llm_c.as_ref(), vec![probe.clone()], eval_c, spec_c.as_ref()).with_web_research(Arc::clone(&llm_c));
                if let Some(app) = app_c { exec = exec.with_approver(app); }
                if let Some(p) = ro_path { exec = exec.with_readonly_probe_paths(vec![p]); }
                if let Some(h) = hub_c { exec = exec.with_probe_hub(h); }
                let outcome = exec.run(&goal_c, &mut |_| {}).await?;
                let commit_msg = match &outcome {
                    ExecutorOutcome::Done { .. } => format!("mochi: complete probe {}", probe.name),
                    ExecutorOutcome::EscalatedToUser { .. } => format!("mochi: wip escalation pause on {}", probe.name),
                    ExecutorOutcome::MaxTurnsReached { .. } => format!("mochi: wip max_turns pause on {}", probe.name),
                };
                let gp = guard.path.clone();
                tokio::task::spawn_blocking(move || stage_and_commit_if_dirty(&gp, &commit_msg))
                    .await.context("git commit panicked")??;
                Ok((guard, probe, outcome))
            }
            .await;
            (idx, res)
        });
    }

    let mut completed: Vec<(usize, WorktreeGuard, ProbeSpec, ExecutorOutcome)> = Vec::new();
    let mut errors: Vec<String> = Vec::new();
    while let Some(joined) = set.join_next().await {
        match joined {
            Ok((idx, Ok((guard, probe, outcome)))) => completed.push((idx, guard, probe, outcome)),
            Ok((_, Err(e))) => errors.push(format!("{e:#}")),
            Err(e) => errors.push(format!("worktree executor task panicked: {e}")),
        }
    }
    if !errors.is_empty() {
        for (_, mut g, _, _) in completed { g.remove_now_async().await; }
        return Err(anyhow!("Parallel worktree executor failure:\n- {}", errors.join("\n- ")));
    }
    completed.sort_by_key(|c| c.0);

    let mut results = Vec::with_capacity(completed.len());
    for (_idx, mut guard, probe, outcome) in completed {
        let (mut merged, mut merge_conflict) = (false, None);
        let br = guard.branch.clone().unwrap_or_default();
        match &outcome {
            ExecutorOutcome::Done { .. } => {
                let (rr, br_c) = (repo_root.clone(), br.clone());
                let merge_out = tokio::task::spawn_blocking(move || {
                    let out = Command::new("git")
                        .arg("-C").arg(&rr)
                        .args(["-c", "user.name=Mochi", "-c", "user.email=mochi@local", "merge", "--no-ff", "--no-edit", &br_c])
                        .output()?;
                    if !out.status.success() {
                        let _ = run_git(&rr, &["merge", "--abort"]);
                    }
                    Ok::<_, anyhow::Error>(out)
                }).await.context("git merge panicked")??;
                if merge_out.status.success() { merged = true; } else {
                    guard.keep_branch = true;
                    let detail = format!("{}\n{}", String::from_utf8_lossy(&merge_out.stdout), String::from_utf8_lossy(&merge_out.stderr)).trim().to_string();
                    merge_conflict = Some(format!("branch '{br}' preserved; {detail}"));
                }
            }
            // Preserve paused worktree branch so Executor resumes without losing partial edits after user replies!
            ExecutorOutcome::EscalatedToUser { .. } => { guard.keep_branch = true; }
            ExecutorOutcome::MaxTurnsReached { .. } => {}
        }
        guard.remove_now_async().await;
        results.push(ProbeWorktreeResult { probe_name: probe.name, branch: br, outcome, merged, merge_conflict });
    }
    if let Some(hub) = &probe_hub {
        for s in &mut all_specs { if let Some(latest) = hub.latest_spec(&s.name) { *s = latest; } }
    }
    crate::worktree_merge::reconcile_merged_worktrees(
        base_config, &repo_root, llm, all_specs, all_ro_paths, evaluator, specifier, approver, goal, &mut results,
    ).await?;
    Ok(results)
}
