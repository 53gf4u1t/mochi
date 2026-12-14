use crate::cache::SpecCache;
use crate::circuit::SpecifierAdjudicator;
use crate::config::MochiConfig;
use crate::executor::{ExecutorLoop, ExecutorOutcome};
use crate::llm::LlmClient;
use crate::probe::{ProbeSpec, SubjectiveEvaluator};
use crate::probe_runner::ProbeRunner;
use crate::sandbox::PermissionApprover;
use crate::session::SessionStore;
use crate::worktree::{ProbeWorktreeResult, run_git, stage_and_commit_if_dirty};
use anyhow::Result;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Verifies merged multi-Probe workspaces and, whenever a git merge conflict or post-merge
/// integration regression occurs, launches a dedicated Merger `ExecutorLoop` holding ALL
/// read-only Probes so every branch is reconciled and verified together.
#[allow(clippy::too_many_arguments)]
pub async fn reconcile_merged_worktrees(
    base_config: &MochiConfig,
    repo_root: &Path,
    llm: Arc<dyn LlmClient>,
    all_specs: Vec<ProbeSpec>,
    all_ro_paths: Vec<PathBuf>,
    evaluator: Option<Arc<dyn SubjectiveEvaluator>>,
    specifier: Arc<dyn SpecifierAdjudicator>,
    approver: Option<Arc<dyn PermissionApprover>>,
    goal: &str,
    results: &mut [ProbeWorktreeResult],
) -> Result<()> {
    let conflicted: Vec<(usize, String, String)> = results
        .iter()
        .enumerate()
        .filter(|(_, r)| !r.merged && matches!(r.outcome, ExecutorOutcome::Done { .. }) && r.merge_conflict.is_some())
        .map(|(i, r)| (i, r.branch.clone(), r.merge_conflict.clone().unwrap_or_default()))
        .collect();

    let mut post_merge_failures = Vec::new();
    if conflicted.is_empty() {
        let merged_count = results.iter().filter(|r| r.merged).count();
        if merged_count <= 1 || all_specs.len() <= 1 || all_specs.iter().all(|s| s.requests.is_empty()) {
            return Ok(());
        }
        if let Ok(cache) = SpecCache::open(&base_config.cache_dir) {
            let runner = ProbeRunner::new(cache, &base_config.workspace_dir).with_adapters_dir(base_config.adapters_dir());
            match runner.run_many(&all_specs, evaluator.clone(), 4).await {
                Ok(reports) => {
                    for rep in reports {
                        if !rep.all_passed() { post_merge_failures.push(rep.format_summary()); }
                    }
                }
                Err(e) => post_merge_failures.push(format!("post-merge probe check error: {e:#}")),
            }
        }
        if post_merge_failures.is_empty() {
            return Ok(());
        }
    }

    let mut merger_cfg = base_config.clone();
    merger_cfg.executor_transcript_override = Some(base_config.executor_thread_transcript_path("merger"));
    if let Some(pid) = &base_config.project_id
        && let Some(cid) = &base_config.conversation_id
        && let Some(store) = SessionStore::from_project_data_dir(&base_config.project_data_dir)
    {
        let _ = store.register_subconversation(pid, cid, "executor:merger", "executor", "subconversations/executors/merger.jsonl");
    }

    let mut prompt = format!(
        "You are Mochi's Merger Executor reconciling parallel Probe worktree outputs on `{}`.\nOriginal goal: {goal}\n",
        base_config.workspace_dir.display()
    );
    if !conflicted.is_empty() {
        prompt.push_str("Unmerged branches with git conflicts (merge each into the current branch, resolve conflicts preserving all features and Adapters, then verify):\n");
        for (_, br, detail) in &conflicted {
            prompt.push_str(&format!("- branch `{br}`: {detail}\n"));
        }
    }
    if !post_merge_failures.is_empty() {
        prompt.push_str("Post-merge integration failures across combined Probes:\n");
        for f in &post_merge_failures {
            prompt.push_str(&format!("{f}\n"));
        }
    }
    prompt.push_str("Ensure 100% of Probes pass together via `mochi probe run` in `bash`, then call `done`.");

    let mut exec = ExecutorLoop::new(&merger_cfg, llm.as_ref(), all_specs, evaluator, specifier.as_ref())
        .with_web_research(Arc::clone(&llm))
        .with_readonly_probe_paths(all_ro_paths);
    if let Some(app) = approver { exec = exec.with_approver(app); }

    let merger_outcome = exec.run(&prompt, &mut |_| {}).await?;
    if let ExecutorOutcome::Done { .. } = merger_outcome {
        let rr = repo_root.to_path_buf();
        let branches: Vec<String> = conflicted.iter().map(|(_, br, _)| br.clone()).collect();
        let _ = tokio::task::spawn_blocking(move || {
            let _ = stage_and_commit_if_dirty(&rr, "mochi: reconcile merged probe branches");
            for br in branches {
                let _ = run_git(&rr, &["branch", "-D", &br]);
            }
        }).await;
        for (idx, _, _) in conflicted {
            results[idx].merged = true;
            results[idx].merge_conflict = None;
        }
    }
    Ok(())
}
