use crate::circuit::SpecifierAdjudicator;
use crate::config::MochiConfig;
use crate::executor::{ExecutorLoop, ExecutorOutcome};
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

struct WorktreeGuard {
    repo_root: PathBuf,
    path: PathBuf,
    branch: String,
    keep_branch: bool,
}

impl Drop for WorktreeGuard {
    fn drop(&mut self) {
        let _ = Command::new("git")
            .arg("-C")
            .arg(&self.repo_root)
            .args(["worktree", "remove", "--force"])
            .arg(&self.path)
            .output();
        let _ = Command::new("git")
            .arg("-C")
            .arg(&self.repo_root)
            .args(["worktree", "prune"])
            .output();
        if !self.keep_branch {
            let _ = Command::new("git")
                .arg("-C")
                .arg(&self.repo_root)
                .args(["branch", "-D", &self.branch])
                .output();
        }
    }
}

pub fn is_git_workspace(workspace: &Path) -> bool {
    Command::new("git")
        .arg("-C")
        .arg(workspace)
        .args(["rev-parse", "--verify", "HEAD"])
        .output()
        .is_ok_and(|o| o.status.success())
}

fn run_git(repo: &Path, args: &[&str]) -> Result<String> {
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

fn sanitize_branch(name: &str) -> String {
    name.chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '-' })
        .collect()
}

pub async fn run_probes_in_parallel_worktrees(
    base_config: &MochiConfig,
    llm: Arc<dyn LlmClient>,
    probes: Vec<(Option<PathBuf>, ProbeSpec)>,
    evaluator: Option<Arc<dyn SubjectiveEvaluator>>,
    specifier: Arc<dyn SpecifierAdjudicator>,
    goal: &str,
    max_parallel: usize,
) -> Result<Vec<ProbeWorktreeResult>> {
    run_probes_in_parallel_worktrees_with_approver(base_config, llm, probes, evaluator, specifier, goal, max_parallel, None).await
}

#[allow(clippy::too_many_arguments)]
pub async fn run_probes_in_parallel_worktrees_with_approver(
    base_config: &MochiConfig,
    llm: Arc<dyn LlmClient>,
    probes: Vec<(Option<PathBuf>, ProbeSpec)>,
    evaluator: Option<Arc<dyn SubjectiveEvaluator>>,
    specifier: Arc<dyn SpecifierAdjudicator>,
    goal: &str,
    max_parallel: usize,
    approver: Option<Arc<dyn PermissionApprover>>,
) -> Result<Vec<ProbeWorktreeResult>> {
    let repo_root = base_config.workspace_dir.clone();
    if !is_git_workspace(&repo_root) {
        return Err(anyhow!("{} is not a git repository with a valid HEAD commit", repo_root.display()));
    }
    fs::create_dir_all(base_config.worktrees_dir())?;
    let sem = Arc::new(Semaphore::new(max_parallel.max(1)));
    let pid = std::process::id();
    type WorktreeJob = (usize, Result<(WorktreeGuard, ProbeSpec, ExecutorOutcome)>);
    let mut set: JoinSet<WorktreeJob> = JoinSet::new();

    for (idx, (ro_path, probe)) in probes.into_iter().enumerate() {
        let branch = format!("mochi/probe-{}-{pid}-{idx}", sanitize_branch(&probe.name));
        let wt_path = base_config.worktrees_dir().join(format!("{}-{pid}-{idx}", sanitize_branch(&probe.name)));
        let wt_str = wt_path.to_string_lossy().to_string();
        run_git(&repo_root, &["worktree", "add", "-b", &branch, &wt_str, "HEAD"])?;
        let guard = WorktreeGuard { repo_root: repo_root.clone(), path: wt_path.clone(), branch, keep_branch: false };

        let mut wt_cfg = base_config.clone();
        wt_cfg.workspace_dir = wt_path.clone();
        wt_cfg.state_dir = wt_path.join(".mochi");
        wt_cfg.executor_transcript_override = Some(base_config.executor_thread_transcript_path(&probe.name));
        if !wt_cfg.extra_allowed_paths.contains(&repo_root) { wt_cfg.extra_allowed_paths.push(repo_root.clone()); }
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

        set.spawn(async move {
            let _permit = perm_sem.acquire_owned().await.expect("semaphore open");
            let res = async {
                let mut exec = ExecutorLoop::new(&wt_cfg, llm_c.as_ref(), vec![probe.clone()], eval_c, spec_c.as_ref());
                if let Some(app) = app_c { exec = exec.with_approver(app); }
                if let Some(p) = ro_path {
                    exec = exec.with_readonly_probe_paths(vec![p]);
                }
                let outcome = exec.run(&goal_c, &mut |_| {}).await?;
                if matches!(outcome, ExecutorOutcome::Done { .. }) {
                    run_git(&guard.path, &["add", "-A", "--", ".", ":(exclude).mochi", ":(exclude).spec_cache"])?;
                    let dirty = !Command::new("git")
                        .arg("-C")
                        .arg(&guard.path)
                        .args(["diff", "--cached", "--quiet"])
                        .status()?
                        .success();
                    if dirty {
                        let msg = format!("mochi: complete probe {}", probe.name);
                        run_git(&guard.path, &["-c", "user.name=Mochi", "-c", "user.email=mochi@local", "commit", "-m", &msg])?;
                    }
                }
                Ok((guard, probe, outcome))
            }
            .await;
            (idx, res)
        });
    }

    let mut completed: Vec<(usize, WorktreeGuard, ProbeSpec, ExecutorOutcome)> = Vec::new();
    while let Some(joined) = set.join_next().await {
        let (idx, res) = joined.context("worktree executor task panicked")?;
        let (guard, probe, outcome) = res?;
        completed.push((idx, guard, probe, outcome));
    }
    completed.sort_by_key(|c| c.0);

    let mut results = Vec::with_capacity(completed.len());
    for (_idx, mut guard, probe, outcome) in completed {
        let (mut merged, mut merge_conflict) = (false, None);
        if matches!(outcome, ExecutorOutcome::Done { .. }) {
            let merge_out = Command::new("git")
                .arg("-C")
                .arg(&repo_root)
                .args(["-c", "user.name=Mochi", "-c", "user.email=mochi@local", "merge", "--no-ff", "--no-edit", &guard.branch])
                .output()?;
            if merge_out.status.success() {
                merged = true;
            } else {
                let _ = run_git(&repo_root, &["merge", "--abort"]);
                guard.keep_branch = true;
                merge_conflict = Some(String::from_utf8_lossy(&merge_out.stderr).trim().to_string());
            }
        }
        results.push(ProbeWorktreeResult {
            probe_name: probe.name,
            branch: guard.branch.clone(),
            outcome,
            merged,
            merge_conflict,
        });
    }
    Ok(results)
}
