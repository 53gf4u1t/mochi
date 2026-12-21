use crate::{
    bg_worker::{BgMsg, RagRecord, SharedRag, index_rag_realtime, resolve_user_escalation},
    clone::{CloneBackend, OptiqCloneClient},
    companion::Companion,
    config::{MochiConfig, ModelRole, UserSettings, parse_model_ref},
    llm::LlmClient,
    provider_chain::ProviderChainClient,
    sandbox::{PermissionApprover, PermissionDecision, PermissionRequest},
    session::SessionStore,
    session_cli::handle_tui_chat_action,
    setup::bootstrap_resources,
    system_log::{SystemEventKind, SystemLogLlmClient, TokenUsageTotals},
    tui_modals::PendingPermissionView,
    tui_state::{CompanionPhase, PendingProviderError, RetryableAction, UiCommand, UiUpdate},
    tui_workspace_tree::ThreadTarget,
};
use async_trait::async_trait;
use opentui::prelude::AppProxy;
use std::{path::PathBuf, sync::{Arc, Mutex}};
use tokio::sync::{Mutex as AsyncMutex, mpsc, oneshot};

fn send_scoped(proxy: &AppProxy, conv_id: Option<&str>, upd: UiUpdate) {
    let _ = proxy.send(match conv_id {
        Some(id) => UiUpdate::Scoped { conv_id: id.to_string(), inner: Box::new(upd) },
        None => upd,
    });
}

fn send_comp_err(proxy: &AppProxy, conv_id: Option<&str>, provider: String, model: String, error: String, retry_action: Option<RetryableAction>) {
    send_scoped(proxy, conv_id, UiUpdate::ProviderError(PendingProviderError { role: ModelRole::Companion, provider, model, error, retry_action }));
}

async fn draft_next_question(orch: &mut Companion, proxy: &AppProxy, conv_id: Option<&str>, provider: String, model: String) {
    match orch.draft_next_question().await {
        Ok(q) => send_scoped(proxy, conv_id, UiUpdate::QuestionReady(q)),
        Err(e) => send_comp_err(proxy, conv_id, provider, model, e.to_string(), None),
    }
}

pub(crate) struct ActiveConvScope {
    pub store: Option<SessionStore>,
    pub project_id: Option<String>,
    pub conversation_id: Option<String>,
}

pub(crate) struct TuiPermissionApprover {
    pub proxy: AppProxy,
    pub prompt_tx: mpsc::UnboundedSender<oneshot::Sender<PermissionDecision>>,
    pub scope: Arc<parking_lot::RwLock<ActiveConvScope>>,
}

#[async_trait]
impl PermissionApprover for TuiPermissionApprover {
    async fn approve(&self, req: &PermissionRequest) -> PermissionDecision {
        let (tx, rx) = oneshot::channel();
        let (store, pid, cid) = {
            let s = self.scope.read();
            (s.store.clone(), s.project_id.clone(), s.conversation_id.clone())
        };
        send_scoped(&self.proxy, cid.as_deref(), UiUpdate::PermissionNeeded(PendingPermissionView {
            paths: req.outside_paths.clone(), command: req.command.clone(), reason: req.reason.clone(),
        }));
        if self.prompt_tx.send(tx).is_err() { return PermissionDecision::Deny; }
        let dec = rx.await.unwrap_or(PermissionDecision::Deny);
        if let Some(store) = store && let Some(pid) = pid {
            let paths = req.outside_paths.clone();
            let _ = tokio::task::spawn_blocking(move || match dec {
                PermissionDecision::AllowForProject => {
                    for p in paths { let _ = store.add_project_allowed_path(&pid, p); }
                }
                PermissionDecision::AllowForConversation => if let Some(cid) = cid {
                    for p in paths { let _ = store.add_conversation_allowed_path(&pid, &cid, p); }
                },
                _ => {}
            }).await;
        }
        dec
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn spawn_ui_command(
    rt: &tokio::runtime::Handle, cmd: UiCommand, config: MochiConfig, config_path: PathBuf,
    proxy: AppProxy, shared_rag: SharedRag, bg_spec_tx: Option<mpsc::UnboundedSender<BgMsg>>,
    session_usage: Arc<Mutex<TokenUsageTotals>>, companion_lock: Arc<AsyncMutex<()>>,
    approver: Arc<dyn PermissionApprover>,
) -> tokio::task::JoinHandle<()> {
    rt.spawn(async move {
        let scoped_conv = config.conversation_id.clone();
        let settings = if config_path.exists() {
            match UserSettings::load_from(&config_path) {
                Ok(s) => s,
                Err(e) => {
                    send_scoped(&proxy, scoped_conv.as_deref(), UiUpdate::WorkerError(format!("Failed to load config ({}): {e}", config_path.display())));
                    return;
                }
            }
        } else { UserSettings::default() };
        match cmd {
            UiCommand::RunSetupBootstrap => {
                let (data_dir, px) = (UserSettings::data_dir(), proxy.clone());
                let upd = match tokio::task::spawn_blocking(move || {
                    bootstrap_resources(&config_path, &data_dir, &settings, false, &mut |m| { let _ = px.send(UiUpdate::SetupProgress(m.into())); })
                }).await {
                    Ok(Ok(r)) => UiUpdate::SetupFinished(r),
                    Ok(Err(e)) => UiUpdate::SetupProgress(format!("Bootstrap failed: {e:#}")),
                    Err(e) => UiUpdate::SetupProgress(format!("Bootstrap panicked: {e}")),
                };
                let _ = proxy.send(upd);
            }
            UiCommand::RefreshReadiness => {
                let data_dir = UserSettings::data_dir();
                if let Ok(r) = tokio::task::spawn_blocking(move || crate::setup::check_readiness(&config_path, &data_dir, &settings)).await {
                    let _ = proxy.send(UiUpdate::ReadinessLoaded(r));
                }
            }
            UiCommand::RefreshExtData { rev } => {
                let (ws, data_dir) = (config.workspace_dir.clone(), UserSettings::data_dir());
                if let Ok((rows, git_commits)) = tokio::task::spawn_blocking(move || crate::tui_views_extra::load_ext_snapshot(&ws, &config_path, &data_dir)).await {
                    let _ = proxy.send(UiUpdate::ExtDataLoaded { rev, rows, git_commits });
                }
            }
            UiCommand::SyncExtensions { ok_prefix, rev } => {
                let (ws, data_dir, cp2) = (config.workspace_dir.clone(), UserSettings::data_dir(), config_path.clone());
                let res = tokio::task::spawn_blocking(move || {
                    let summary = crate::ext_store::sync_from_settings(&ws, &data_dir, &settings).map(|rep| match ok_prefix {
                        Some(m) => format!("{m} · {}", rep.summary()),
                        None => format!("Extensions sync: {}", rep.summary()),
                    }).map_err(|e| e.to_string());
                    let (rows, git_commits) = crate::tui_views_extra::load_ext_snapshot(&ws, &cp2, &data_dir);
                    (summary, rows, git_commits)
                }).await;
                if let Ok((summary, rows, git_commits)) = res {
                    let _ = proxy.send(UiUpdate::ExtSynced { rev, summary });
                    let _ = proxy.send(UiUpdate::ExtDataLoaded { rev: rev.wrapping_add(1), rows, git_commits });
                }
            }
            UiCommand::RefreshSessions => {
                let (data_dir, pid, cid) = (UserSettings::data_dir(), config.project_id.clone(), config.conversation_id.clone());
                if let Ok(items) = tokio::task::spawn_blocking(move || crate::tui_sessions::load_all_sessions(&data_dir, pid.as_deref(), cid.as_deref())).await {
                    let _ = proxy.send(UiUpdate::SessionsLoaded(items));
                }
            }
            UiCommand::LoadStats { range, project_only } => {
                let (data_dir, pid, scope_label) = (
                    UserSettings::data_dir(),
                    if project_only { config.project_id.clone() } else { None },
                    if project_only { Some(config.project_name.clone()) } else { None },
                );
                let res = tokio::task::spawn_blocking(move || {
                    crate::usage_stats::load_usage_report(&data_dir, crate::usage_stats::UsageFilter { range, project_id: pid, scope_label, today: None })
                }).await;
                let upd = match res {
                    Ok(Ok(rep)) => UiUpdate::StatsLoaded(Ok(Box::new(rep))),
                    Ok(Err(e)) => UiUpdate::StatsLoaded(Err(format!("{e:#}"))),
                    Err(e) => UiUpdate::StatsLoaded(Err(format!("stats task panicked: {e}"))),
                };
                let _ = proxy.send(upd);
            }
            UiCommand::ExportStatsCard { range, project_only, open_after } => {
                let (data_dir, pid, scope_label) = (
                    UserSettings::data_dir(),
                    if project_only { config.project_id.clone() } else { None },
                    if project_only { Some(config.project_name.clone()) } else { None },
                );
                let res = tokio::task::spawn_blocking(move || -> anyhow::Result<PathBuf> {
                    let rep = crate::usage_stats::load_usage_report(&data_dir, crate::usage_stats::UsageFilter { range, project_id: pid, scope_label, today: None })?;
                    let dest = data_dir.join("exports").join(format!("mochi-usage-{}.svg", rep.range.short_label().to_ascii_lowercase()));
                    let saved = crate::usage_card::export_share_card(&rep, &dest)?;
                    if open_after { open::that(&saved)?; }
                    Ok(saved)
                }).await;
                let upd = match res {
                    Ok(Ok(p)) => UiUpdate::StatsExported(Ok(p)),
                    Ok(Err(e)) => UiUpdate::StatsExported(Err(format!("{e:#}"))),
                    Err(e) => UiUpdate::StatsExported(Err(format!("export task panicked: {e}"))),
                };
                let _ = proxy.send(upd);
            }
            UiCommand::LoadLatestReport => {
                let cdir = config.conversation_dir.clone();
                let res = tokio::task::spawn_blocking(move || crate::report::load_latest_walkthrough(&cdir)).await;
                let upd = match res {
                    Ok(Ok(opt)) => UiUpdate::ReportLoaded(Ok(opt.map(Box::new))),
                    Ok(Err(e)) => UiUpdate::ReportLoaded(Err(format!("{e:#}"))),
                    Err(e) => UiUpdate::ReportLoaded(Err(format!("report load panicked: {e}"))),
                };
                send_scoped(&proxy, scoped_conv.as_deref(), upd);
            }
            UiCommand::VerifyLatestReport => {
                let cdir = config.conversation_dir.clone();
                let loaded = tokio::task::spawn_blocking(move || crate::report::load_latest_walkthrough(&cdir)).await;
                let upd = match loaded {
                    Ok(Ok(Some(rep))) => match crate::report::verify_walkthrough_live(&rep, &config.probes_dir(), &config.cache_dir, config.sandbox_enabled).await {
                        Ok(live) => UiUpdate::ReportVerified(Ok(live)),
                        Err(e) => UiUpdate::ReportVerified(Err(format!("{e:#}"))),
                    },
                    Ok(Ok(None)) => UiUpdate::ReportVerified(Err("No walkthrough report found for this conversation.".into())),
                    Ok(Err(e)) => UiUpdate::ReportVerified(Err(format!("{e:#}"))),
                    Err(e) => UiUpdate::ReportVerified(Err(format!("report verify panicked: {e}"))),
                };
                send_scoped(&proxy, scoped_conv.as_deref(), upd);
            }
            UiCommand::ExportLatestReport => {
                let (cdir, data_dir) = (config.conversation_dir.clone(), UserSettings::data_dir());
                let res = tokio::task::spawn_blocking(move || -> anyhow::Result<PathBuf> {
                    let Some(rep) = crate::report::load_latest_walkthrough(&cdir)? else {
                        anyhow::bail!("No walkthrough report found for this conversation.");
                    };
                    let dest = data_dir.join("exports").join(format!("{}.html", rep.run_id));
                    crate::report::export_walkthrough(&rep, &dest)
                }).await;
                let upd = match res {
                    Ok(Ok(p)) => UiUpdate::ReportExported(Ok(p)),
                    Ok(Err(e)) => UiUpdate::ReportExported(Err(format!("{e:#}"))),
                    Err(e) => UiUpdate::ReportExported(Err(format!("report export panicked: {e}"))),
                };
                send_scoped(&proxy, scoped_conv.as_deref(), upd);
            }
            UiCommand::OpenPath(path) => {
                let res = tokio::task::spawn_blocking(move || open::that(&path).map_err(|e| format!("Failed to open {}: {e}", path.display()))).await;
                if let Ok(Err(e)) = res {
                    send_scoped(&proxy, scoped_conv.as_deref(), UiUpdate::WorkerError(e));
                }
            }
            UiCommand::ToggleProjectNetwork => {
                let (pdir, pid_opt, cur_proj_net) = (config.project_data_dir.clone(), config.project_id.clone(), config.project_allow_network);
                let res = tokio::task::spawn_blocking(move || -> anyhow::Result<bool> {
                    let Some(pid) = pid_opt else { anyhow::bail!("No active project to update network policy."); };
                    let Some(store) = SessionStore::from_project_data_dir(&pdir) else { anyhow::bail!("Cannot locate session store for project."); };
                    let next = !cur_proj_net;
                    store.set_project_allow_network(&pid, next)?;
                    Ok(next)
                }).await;
                let upd = match res {
                    Ok(Ok(allow)) => UiUpdate::NetworkAllowanceUpdated(Ok(allow)),
                    Ok(Err(e)) => UiUpdate::NetworkAllowanceUpdated(Err(format!("{e:#}"))),
                    Err(e) => UiUpdate::NetworkAllowanceUpdated(Err(format!("network toggle panicked: {e}"))),
                };
                let _ = proxy.send(upd);
            }
            UiCommand::RunOAuthLogin { cancel } => {
                let px = proxy.clone();
                let res = crate::auth::run_device_login(None, Some(&cancel), &move |url: &str, code: &str| {
                    crate::auth::open_browser(url);
                    let _ = px.send(UiUpdate::OAuthCode(url.to_string(), code.to_string()));
                }).await.map_err(|e| e.to_string());
                let _ = proxy.send(UiUpdate::OAuthDone(res));
            }
            UiCommand::FetchCatalog(provs) => {
                let models = crate::models_cache::fetch_catalogs_for_providers(&provs).await;
                if !models.is_empty() { let _ = proxy.send(UiUpdate::SetupCatalogLoaded(models)); }
            }
            UiCommand::ManageChat(act) => {
                let upd = match tokio::task::spawn_blocking(move || handle_tui_chat_action(act, &config, &settings)).await {
                    Ok(Ok(u)) => u,
                    Ok(Err(e)) => UiUpdate::WorkerError(e.to_string()),
                    Err(e) => UiUpdate::WorkerError(format!("Conversation action panicked: {e}")),
                };
                let _ = proxy.send(upd);
            }
            UiCommand::ProviderSwitched => {
                if let Some(btx) = bg_spec_tx && btx.send(BgMsg::ReloadSettings).is_err() {
                    send_scoped(&proxy, scoped_conv.as_deref(), UiUpdate::WorkerError("Background pipeline worker stopped unexpectedly.".into()));
                }
            }
            UiCommand::SendThreadMessage { target, text, sent_ms } => {
                let conv = scoped_conv.as_deref();
                match &target {
                    ThreadTarget::Executor { slug } => {
                        let slug_s = slug.clone();
                        let upd = if let Some(btx) = bg_spec_tx {
                            if btx.send(BgMsg::ResumeExecutor { config: config.with_settings(&settings), probe_name: slug_s.clone(), note: format!("[Direct User Steering]: {text}") }).is_ok() {
                                UiUpdate::ThreadMessageDone { target, reply: format!("Delivered direct steering note to Executor ({slug_s}).") }
                            } else {
                                UiUpdate::WorkerError("Executor background worker channel closed.".into())
                            }
                        } else { UiUpdate::WorkerError("Executor worker unavailable.".into()) };
                        send_scoped(&proxy, conv, upd);
                    }
                    ThreadTarget::ProjectFact => {
                        let Some(llm_client) = ProviderChainClient::from_settings(&settings, None) else {
                            let (res_prov, _) = parse_model_ref(&settings.research_model, settings.active_provider());
                            send_scoped(&proxy, conv, UiUpdate::WorkerError(format!("No credentials configured for {} (Project Fact Agent).", UserSettings::provider_label_for(res_prov))));
                            return;
                        };
                        let run_cfg = config.with_settings(&settings);
                        let counting = Arc::new(SystemLogLlmClient::with_shared(Arc::new(llm_client), session_usage).with_run_context(
                            std::time::Instant::now(), run_cfg.research_model.clone(), run_cfg.conversation_dir.clone(),
                            run_cfg.project_id.clone(), run_cfg.conversation_id.clone(),
                        ));
                        crate::system_log::emit(run_cfg.project_id.as_deref(), run_cfg.conversation_id.as_deref(),
                            SystemEventKind::UserMessage { channel: "tui_project_fact".into(), chars: text.len(), attachments: 0 });
                        let mut agent = crate::research::ProjectFactAgent::new(&run_cfg, counting);
                        let upd = match agent.ask_at(&text, crate::envelope::Entity::User, sent_ms).await {
                            Ok(reply) => UiUpdate::ThreadMessageDone { target, reply },
                            Err(e) => UiUpdate::WorkerError(format!("Project Fact Agent error: {e:#}")),
                        };
                        send_scoped(&proxy, conv, upd);
                    }
                    ThreadTarget::ProbeWorker { .. } => send_scoped(&proxy, conv, UiUpdate::WorkerError("Completed Probe worker thread is read-only; steer Specifier or Executor instead.".into())),
                    ThreadTarget::Companion => {}
                }
            }
            UiCommand::ReplyPermission(_) | UiCommand::CancelActiveWork => {}
            llm_cmd => {
                let (p, b) = parse_model_ref(&settings.companion_model, settings.active_provider());
                let (comp_prov, comp_bare) = (p.to_string(), b.to_string());
                let Some(chain) = ProviderChainClient::from_settings(&settings, None) else {
                    let retry = match llm_cmd {
                        UiCommand::SendUserMessage { text, .. } => Some(RetryableAction::SendUserMessage(text)),
                        UiCommand::AnswerPendingQuestion { question, answer } => Some(RetryableAction::AnswerPendingQuestion { question, answer }),
                        _ => None,
                    };
                    let err = format!("No credentials configured for {}. Sign in or switch model/profile.", UserSettings::provider_label_for(&comp_prov));
                    send_comp_err(&proxy, scoped_conv.as_deref(), comp_prov, comp_bare, err, retry);
                    return;
                };
                let config = config.with_settings(&settings);
                let llm: Arc<dyn LlmClient> = Arc::new(SystemLogLlmClient::with_shared(Arc::new(chain), session_usage).with_run_context(
                    std::time::Instant::now(), config.companion_model.clone(), config.conversation_dir.clone(), config.project_id.clone(), config.conversation_id.clone(),
                ));
                let clone_opt: Option<Arc<dyn CloneBackend>> = Some(Arc::new(OptiqCloneClient::new(config.clone_url.clone(), config.clone_model.clone(), config.clone_adapter.clone())));
                let (conv_id, conv) = (config.conversation_id.clone().unwrap_or_else(|| "tui".into()), scoped_conv.as_deref());
                match llm_cmd {
                    UiCommand::SendUserMessage { text, sent_ms } => {
                        let _turn_guard = companion_lock.lock().await;
                        let mut orch = Companion::new(config.clone(), llm, clone_opt).with_approver(Arc::clone(&approver));
                        send_scoped(&proxy, conv, UiUpdate::CompanionPhase(CompanionPhase::Acknowledging));
                        let (spx, sconv) = (proxy.clone(), scoped_conv.clone());
                        let on_delta = Arc::new(move |delta: &str| send_scoped(&spx, sconv.as_deref(), UiUpdate::ChatStreamDelta(delta.to_string())));
                        let on_plan: Option<crate::companion::PlanDispatchCallback> = bg_spec_tx.map(|btx| {
                            let (fpx, fconv, fcfg) = (proxy.clone(), scoped_conv.clone(), config.clone());
                            Arc::new(move |plan: crate::companion::DispatchedPlan| {
                                send_scoped(&fpx, fconv.as_deref(), UiUpdate::TurnForwarded(plan.summary.clone()));
                                if btx.send(BgMsg::ExecutePlan { config: fcfg.clone(), plan }).is_err() {
                                    send_scoped(&fpx, fconv.as_deref(), UiUpdate::WorkerError("Background pipeline worker channel closed while dispatching plan.".into()));
                                }
                            }) as crate::companion::PlanDispatchCallback
                        });
                        let turn_t0 = std::time::Instant::now();
                        match orch.handle_user_message_at(&text, sent_ms, Some(on_delta), on_plan).await {
                            Ok(outcome) => {
                                if let Some(reply) = outcome.reply { send_scoped(&proxy, conv, UiUpdate::ChatLine(format!("Companion: {reply}"))); }
                                if let Some(msg) = outcome.fast_path_summary {
                                    let tel = crate::report::RunTelemetrySnapshot {
                                        turns: 1, wall_ms: turn_t0.elapsed().as_millis() as u64,
                                        model: config.executor_model.clone(), ..Default::default()
                                    };
                                    if let Ok(rep) = crate::report::finalize_run_walkthrough(&config, text.clone(), msg.clone(), false, false, &[], None, tel).await {
                                        send_scoped(&proxy, conv, UiUpdate::ReportReady(Box::new(rep)));
                                    }
                                    send_scoped(&proxy, conv, UiUpdate::ExecFinished(msg));
                                }
                                if let Some(q) = outcome.question { send_scoped(&proxy, conv, UiUpdate::QuestionReady(q)); }
                                else if outcome.dispatched_plan_summary.is_some() || outcome.plan_committed.is_some() {
                                    send_scoped(&proxy, conv, UiUpdate::CompanionPhase(CompanionPhase::DraftingQuestion));
                                    draft_next_question(&mut orch, &proxy, conv, comp_prov, comp_bare).await;
                                } else { send_scoped(&proxy, conv, UiUpdate::CompanionPhase(CompanionPhase::Idle)); }
                            }
                            Err(e) => send_comp_err(&proxy, conv, comp_prov, comp_bare, e.to_string(), Some(RetryableAction::SendUserMessage(text))),
                        }
                    }
                    UiCommand::AnswerPendingQuestion { question, answer } => {
                        let _turn_guard = companion_lock.lock().await;
                        let mut orch = Companion::new(config.clone(), llm, clone_opt).with_approver(Arc::clone(&approver));
                        send_scoped(&proxy, conv, UiUpdate::CompanionPhase(CompanionPhase::DraftingQuestion));
                        match orch.ingest_user_answer(&question, &answer, None, Some(&config.training_jsonl_path()), &config.project_name, &conv_id).await {
                            Ok(ts) => {
                                let (cfg_r, set_r, rag_r) = (config.clone(), settings.clone(), Arc::clone(&shared_rag));
                                let rec = RagRecord {
                                    project: config.project_name.clone(), chat_id: conv_id.clone(), prompt: ts.question.clone(),
                                    verdict: ts.response.clone(), reasoning: ts.note.clone().unwrap_or_default(),
                                    source: "companion_qa".into(), media_paths: ts.media_paths.clone(),
                                };
                                tokio::task::spawn_blocking(move || index_rag_realtime(&rag_r, &cfg_r, &set_r, &rec));
                                if orch.has_active_requirement() && let Some(btx) = bg_spec_tx {
                                    let prompt = format!("User answered \"{}\": {} (note: {}). Update Probes via `commit_probe_plan` if this changes requirements.",
                                        ts.question, ts.response, ts.note.as_deref().unwrap_or("(none)"));
                                    if btx.send(BgMsg::ResolveContradiction { config: config.clone(), prompt }).is_err() {
                                        send_scoped(&proxy, conv, UiUpdate::WorkerError("Background pipeline worker channel closed while updating probes.".into()));
                                    }
                                }
                                draft_next_question(&mut orch, &proxy, conv, comp_prov, comp_bare).await;
                            }
                            Err(e) => send_comp_err(&proxy, conv, comp_prov, comp_bare, e.to_string(), Some(RetryableAction::AnswerPendingQuestion { question, answer })),
                        }
                    }
                    UiCommand::ResolveEscalation { escalation, resolution, reasoning } => {
                        let msg = resolve_user_escalation(&config, &settings, llm.as_ref(), &shared_rag, &conv_id, &escalation, &resolution, &reasoning, bg_spec_tx.as_ref()).await;
                        send_scoped(&proxy, conv, UiUpdate::PhaseMilestone(format!("⚠ {msg}")));
                    }
                    UiCommand::RunLearn { focus, rev } => {
                        match crate::ext_maintainer::run_learn_from_conversation(&config, llm, focus.as_deref()).await {
                            Ok(summary) => {
                                send_scoped(&proxy, conv, UiUpdate::PhaseMilestone(format!("✦ /learn: {summary}")));
                                let (ws, data_dir, cp2) = (config.workspace_dir.clone(), UserSettings::data_dir(), config_path.clone());
                                if let Ok((rows, git_commits)) = tokio::task::spawn_blocking(move || crate::tui_views_extra::load_ext_snapshot(&ws, &cp2, &data_dir)).await {
                                    let _ = proxy.send(UiUpdate::ExtDataLoaded { rev: rev.wrapping_add(1), rows, git_commits });
                                }
                            }
                            Err(e) => send_scoped(&proxy, conv, UiUpdate::WorkerError(format!("/learn failed: {e:#}"))),
                        }
                    }
                    _ => {}
                }
            }
        }
    })
}
