use crate::{
    cache::SpecCache, circuit::SpecifierAdjudicator, config::MochiConfig, executor::{ExecutorLoop, ExecutorOutcome},
    llm::LlmClient, probe::{ProbeSpec, SubjectiveEvaluator}, probe_hub::ProbeHub, probe_runner::ProbeRunner,
    sandbox::PermissionApprover, session::SessionStore, worktree::{ProbeWorktreeResult, run_git, stage_and_commit_if_dirty},
};
use anyhow::Result;
use std::{fmt::Write as _, path::{Path, PathBuf}, sync::Arc};

#[allow(clippy::too_many_arguments)]
pub async fn reconcile_merged_worktrees(
    base_config: &MochiConfig, repo_root: &Path, llm: Arc<dyn LlmClient>, all_specs: Vec<ProbeSpec>, all_ro_paths: Vec<PathBuf>,
    evaluator: Option<Arc<dyn SubjectiveEvaluator>>, specifier: Arc<dyn SpecifierAdjudicator>,
    approver: Option<Arc<dyn PermissionApprover>>, probe_hub: Option<Arc<ProbeHub>>, goal: &str, results: &mut [ProbeWorktreeResult],
) -> Result<()> {
    let conflicted: Vec<(usize, String, String)> = results.iter().enumerate()
        .filter(|(_, r)| !r.merged && matches!(r.outcome, ExecutorOutcome::Done { .. }) && r.merge_conflict.is_some())
        .map(|(i, r)| (i, r.branch.clone(), r.merge_conflict.clone().unwrap_or_default())).collect();
    let mut post_merge_failures = Vec::new();
    if conflicted.is_empty() {
        if results.iter().filter(|r| r.merged).count() == 0 || all_specs.iter().all(|s| s.requests.is_empty()) { return Ok(()); }
        let cache = SpecCache::open(&base_config.cache_dir)?;
        match ProbeRunner::new(cache, &base_config.workspace_dir).with_probes_dir(base_config.probes_dir()).with_tool_outputs_dir(base_config.tool_outputs_dir()).with_sandbox_enabled(base_config.sandbox_enabled).run_many(&all_specs, evaluator.clone(), 4).await {
            Ok(reps) => post_merge_failures.extend(reps.into_iter().filter(|r| !r.all_passed()).map(|r| r.format_summary())),
            Err(e) => post_merge_failures.push(format!("post-merge probe check error: {e:#}")),
        }
        if post_merge_failures.is_empty() { return Ok(()); }
    }
    let mut merger_cfg = base_config.clone();
    merger_cfg.executor_transcript_override = Some(base_config.executor_thread_transcript_path("merger"));
    if let Some(pid) = &base_config.project_id && let Some(cid) = &base_config.conversation_id
        && let Some(store) = SessionStore::from_project_data_dir(&base_config.project_data_dir)
    {
        let _ = store.register_subconversation(pid, cid, "executor:merger", "executor", "subconversations/executors/merger.jsonl");
    }
    let mut prompt = format!("You are Mochi's Merger Executor reconciling parallel Probe worktree outputs on `{}`.\nOriginal goal: {goal}\n", base_config.workspace_dir.display());
    if !conflicted.is_empty() {
        prompt.push_str("Unmerged branches with git conflicts (merge each into the current branch, resolve conflicts preserving all features, then verify):\n");
        for (_, br, detail) in &conflicted { let _ = writeln!(prompt, "- branch `{br}`: {detail}"); }
    }
    if !post_merge_failures.is_empty() {
        prompt.push_str("Post-merge verification failures on the merged workspace (e.g., cross-Probe interactions or gitignored build artifacts not committed by git merge):\n");
        for f in &post_merge_failures { let _ = writeln!(prompt, "{f}"); }
    }
    prompt.push_str("Ensure 100% of Probes pass together via `mochi probe run` in `bash`, then call `done`.");
    let mut exec = ExecutorLoop::new(&merger_cfg, llm.as_ref(), all_specs, evaluator, specifier.as_ref())
        .with_web_research(Arc::clone(&llm)).with_readonly_probe_paths(all_ro_paths);
    if let Some(app) = approver { exec = exec.with_approver(app); }
    if let Some(h) = probe_hub { exec = exec.with_probe_hub(h); }
    match exec.run(&prompt, &mut |_| {}).await? {
        ExecutorOutcome::Done { .. } => {
            let (rr, branches) = (repo_root.to_path_buf(), conflicted.iter().map(|(_, br, _)| br.clone()).collect::<Vec<_>>());
            tokio::task::spawn_blocking(move || -> Result<()> {
                let _auth = crate::shell::begin_authorized_write(&rr);
                stage_and_commit_if_dirty(&rr, "mochi: reconcile merged probe branches")?;
                for br in branches { let _ = run_git(&rr, &["branch", "-D", &br]); }
                Ok(())
            }).await.map_err(|e| anyhow::anyhow!("merge reconcile task panicked: {e}"))??;
            for (idx, _, _) in conflicted { results[idx].merged = true; results[idx].merge_conflict = None; }
        }
        other => {
            if !post_merge_failures.is_empty() {
                for r in results.iter_mut().filter(|r| r.merged) {
                    r.merged = false;
                    r.merge_conflict = Some(format!("post-merge probe verification unresolved ({other:?})"));
                }
            }
        }
    }
    Ok(())
}
