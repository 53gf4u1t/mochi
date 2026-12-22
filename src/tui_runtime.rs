//! TUI runtime: single-owner `Specifier` actor (with live `ExecutorPool` event loop + instant cancel)
//! and off-thread utility command runner (setup, extensions, stats, reports, sessions, `/learn`).
use crate::{
    clone::{CloneBackend, JudgeEscalation, OptiqCloneClient, RagRecord, SharedRag, index_rag_realtime},
    config::{MochiConfig, ModelRole, UserSettings, parse_model_ref},
    executor_pool::{PoolEvent, SendOutcome}, ledger::LivingLedger, llm::{LlmClient, TextDeltaCallback},
    provider_chain::ProviderChainClient, sandbox::{PermissionApprover, PermissionDecision, PermissionRequest},
    session::SessionStore, session_cli::handle_tui_chat_action, setup::bootstrap_resources,
    specifier::{ClarifyingQuestion, Specifier, SpecifierEvent, SpecifierTurnOutcome, UserAnswer},
    system_log::{SystemLogLlmClient, TokenUsageTotals}, tui_modals::PendingPermissionView,
    tui_state::{PendingProviderError, PipelinePhase, RetryableAction, SpecifierPhase, UiCommand, UiUpdate},
    tui_workspace_tree::ThreadTarget, usage_stats::{UsageFilter, UsageRange},
};
use async_trait::async_trait;
use opentui::prelude::AppProxy;
use std::{path::{Path, PathBuf}, sync::{Arc, Mutex}, time::Instant};
use tokio::sync::{Notify, mpsc, oneshot};

fn send_scoped(proxy: &AppProxy, conv_id: Option<&str>, upd: UiUpdate) {
    let _ = proxy.send(match conv_id { Some(id) => UiUpdate::Scoped { conv_id: id.to_string(), inner: Box::new(upd) }, None => upd });
}
fn send_spec_err(proxy: &AppProxy, conv_id: Option<&str>, provider: String, model: String, error: String, retry_action: Option<RetryableAction>) {
    send_scoped(proxy, conv_id, UiUpdate::ProviderError(PendingProviderError { role: ModelRole::Specifier, provider, model, error, retry_action }));
}
fn make_logged_llm(chain: ProviderChainClient, session_usage: Arc<Mutex<TokenUsageTotals>>, cfg: &MochiConfig) -> Arc<dyn LlmClient> {
    Arc::new(SystemLogLlmClient::with_shared(Arc::new(chain), session_usage).with_run_context(
        Instant::now(), cfg.specifier_model.clone(), cfg.conversation_dir.clone(), cfg.project_id.clone(), cfg.conversation_id.clone(),
    ))
}
fn make_delta_cb(proxy: &AppProxy, conv_id: Option<String>) -> TextDeltaCallback {
    let spx = proxy.clone(); Arc::new(move |delta: &str| send_scoped(&spx, conv_id.as_deref(), UiUpdate::ChatStreamDelta(delta.to_string())))
}
fn cancel_specifier(specifier: &mut Option<Specifier>, proxy: &AppProxy, conv: Option<&str>) {
    if let Some(mut s) = specifier.take() { s.shutdown(); }
    send_scoped(proxy, conv, UiUpdate::SpecifierPhase(SpecifierPhase::Idle));
    send_scoped(proxy, conv, UiUpdate::PipelinePhase(PipelinePhase::Idle));
}
fn reload_specifier_runtime(specifier: &mut Option<Specifier>, config: &MochiConfig, config_path: &Path, session_usage: &Arc<Mutex<TokenUsageTotals>>) {
    if let Some(spec) = specifier.as_mut() && let Ok(settings) = load_settings_checked(config_path)
        && let Some(chain) = ProviderChainClient::from_settings(&settings, None)
    {
        let run_cfg = config.clone().with_settings(&settings);
        let llm = make_logged_llm(chain, Arc::clone(session_usage), &run_cfg);
        spec.update_runtime(run_cfg, settings, llm);
    }
}
fn join_anyhow<T>(res: Result<anyhow::Result<T>, tokio::task::JoinError>, label: &str) -> std::result::Result<T, String> {
    match res { Ok(Ok(v)) => Ok(v), Ok(Err(e)) => Err(format!("{e:#}")), Err(e) => Err(format!("{label} panicked: {e}")) }
}
fn usage_filter_for(config: &MochiConfig, range: UsageRange, project_only: bool) -> UsageFilter {
    UsageFilter { range, project_id: project_only.then(|| config.project_id.clone()).flatten(), scope_label: project_only.then(|| config.project_name.clone()), today: None }
}
fn load_settings_checked(config_path: &Path) -> Result<UserSettings, String> {
    if config_path.exists() { UserSettings::load_from(config_path).map_err(|e| format!("Failed to load config ({}): {e}", config_path.display())) } else { Ok(UserSettings::default()) }
}

pub(crate) struct ActiveConvScope { pub store: Option<SessionStore>, pub project_id: Option<String>, pub conversation_id: Option<String> }
pub(crate) struct TuiPermissionApprover { pub proxy: AppProxy, pub prompt_tx: mpsc::UnboundedSender<oneshot::Sender<PermissionDecision>>, pub scope: Arc<parking_lot::RwLock<ActiveConvScope>> }

#[async_trait]
impl PermissionApprover for TuiPermissionApprover {
    async fn approve(&self, req: &PermissionRequest) -> PermissionDecision {
        let (tx, rx) = oneshot::channel();
        let (store, pid, cid) = { let s = self.scope.read(); (s.store.clone(), s.project_id.clone(), s.conversation_id.clone()) };
        send_scoped(&self.proxy, cid.as_deref(), UiUpdate::PermissionNeeded(PendingPermissionView { paths: req.outside_paths.clone(), command: req.command.clone(), reason: req.reason.clone() }));
        if self.prompt_tx.send(tx).is_err() { return PermissionDecision::Deny; }
        let dec = rx.await.unwrap_or(PermissionDecision::Deny);
        if let (Some(store), Some(pid)) = (store, pid) {
            let paths = req.outside_paths.clone();
            let _ = tokio::task::spawn_blocking(move || match dec {
                PermissionDecision::AllowForProject => for p in paths { let _ = store.add_project_allowed_path(&pid, p); },
                PermissionDecision::AllowForConversation => if let Some(cid) = cid { for p in paths { let _ = store.add_conversation_allowed_path(&pid, &cid, p); } },
                _ => {}
            }).await;
        }
        dec
    }
}

pub(crate) enum ActorMsg {
    SendUserMessage { text: String, sent_ms: u64 },
    AnswerPendingQuestion { question: ClarifyingQuestion, answer: UserAnswer },
    ResolveEscalation { escalation: JudgeEscalation, resolution: String, reasoning: String },
    SteerExecutor { probe_name: String, target: ThreadTarget, text: String },
    ReloadSettings, SwitchConversation(Box<MochiConfig>), UpdateConfig(Box<MochiConfig>),
}

fn build_specifier_instance(
    base_config: &MochiConfig, settings: &UserSettings, session_usage: &Arc<Mutex<TokenUsageTotals>>,
    approver: &Arc<dyn PermissionApprover>, proxy: &AppProxy,
) -> std::result::Result<Specifier, (String, String, String)> {
    let (p, b) = parse_model_ref(&settings.specifier_model, settings.active_provider());
    let (prov, bare) = (p.to_string(), b.to_string());
    let Some(chain) = ProviderChainClient::from_settings(settings, None) else {
        return Err((prov.clone(), bare, format!("No credentials configured for {}. Sign in or switch model/profile.", UserSettings::provider_label_for(&prov))));
    };
    let config = base_config.clone().with_settings(settings);
    let llm = make_logged_llm(chain, Arc::clone(session_usage), &config);
    let clone_backend: Arc<dyn CloneBackend> = Arc::new(OptiqCloneClient::new(config.clone_url.clone(), config.clone_model.clone(), config.clone_adapter.clone()));
    let (conv_id, ledger_path, ev_proxy) = (config.conversation_id.clone(), config.ledger_path(), proxy.clone());
    let on_event = Arc::new(move |ev: SpecifierEvent| {
        let cid = conv_id.as_deref();
        match ev {
            SpecifierEvent::Status(msg) => if msg.to_ascii_lowercase().contains("hardener") { send_scoped(&ev_proxy, cid, UiUpdate::SpecifierPhase(SpecifierPhase::Hardening)); },
            SpecifierEvent::StepsUpdated { target, steps } => send_scoped(&ev_proxy, cid, UiUpdate::StepsUpdated { target, steps }),
            SpecifierEvent::HardenerReply { slug, reply } => {
                send_scoped(&ev_proxy, cid, UiUpdate::SpecifierPhase(SpecifierPhase::Thinking));
                if !reply.lines().next().unwrap_or("").trim().is_empty() { send_scoped(&ev_proxy, cid, UiUpdate::ProbeStageUpdated { probe_name: slug, stage: "HARDENED".into() }); }
            }
            SpecifierEvent::ProbePublished { probe_name, is_update } => {
                send_scoped(&ev_proxy, cid, UiUpdate::ProbePublished { probe_name, is_update });
                if let Ok(ledger) = LivingLedger::load(&ledger_path) { send_scoped(&ev_proxy, cid, UiUpdate::LedgerUpdated(ledger)); }
            }
            SpecifierEvent::ExecutorEvent { probe_name, event } => send_scoped(&ev_proxy, cid, UiUpdate::ExecEvent { probe_name, event }),
            SpecifierEvent::ExecutorFinished { probe_name, passed, merged, summary } => {
                send_scoped(&ev_proxy, cid, UiUpdate::ExecutorFinished { probe_name, passed, merged, summary });
                if let Ok(ledger) = LivingLedger::load(&ledger_path) { send_scoped(&ev_proxy, cid, UiUpdate::LedgerUpdated(ledger)); }
            }
            SpecifierEvent::JudgeEscalated(esc) => send_scoped(&ev_proxy, cid, UiUpdate::EscalationNeeded(esc)),
            SpecifierEvent::WalkthroughReady(rep) => send_scoped(&ev_proxy, cid, UiUpdate::ReportReady(rep)),
        }
    });
    Specifier::new(config, settings.clone(), llm)
        .map(|s| s.with_clone(clone_backend).with_approver(Arc::clone(approver)).with_shared_usage(Arc::clone(session_usage)).with_event_callback(on_event))
        .map_err(|e| (prov, bare, e.to_string()))
}

fn deliver_turn_outcome(proxy: &AppProxy, conv_id: Option<&str>, outcome: SpecifierTurnOutcome) {
    if !outcome.assistant_text.trim().is_empty() { send_scoped(proxy, conv_id, UiUpdate::ChatLine(format!("Specifier: {}", outcome.assistant_text.trim()))); }
    if let Some(q) = outcome.question { send_scoped(proxy, conv_id, UiUpdate::QuestionReady(q)); }
    else { send_scoped(proxy, conv_id, UiUpdate::SpecifierPhase(SpecifierPhase::Idle)); }
    for esc in outcome.escalations { send_scoped(proxy, conv_id, UiUpdate::EscalationNeeded(esc)); }
}

enum ActorInput { Command(ActorMsg), PoolEvent(PoolEvent) }

/// Spawns the single-owner interactive `Specifier` actor on the tokio runtime.
#[allow(clippy::too_many_arguments)]
pub(crate) fn spawn_specifier_actor(
    rt: &tokio::runtime::Handle, initial_config: MochiConfig, config_path: PathBuf, proxy: AppProxy,
    shared_rag: SharedRag, session_usage: Arc<Mutex<TokenUsageTotals>>,
    approver: Arc<dyn PermissionApprover>, cancel_notify: Arc<Notify>,
) -> mpsc::UnboundedSender<ActorMsg> {
    let (tx, mut rx) = mpsc::unbounded_channel::<ActorMsg>();
    rt.spawn(async move {
        let (mut config, mut specifier) = (initial_config, None::<Specifier>);
        loop {
            let next = tokio::select! {
                msg = rx.recv() => match msg { Some(m) => ActorInput::Command(m), None => break },
                ev = async { match &mut specifier { Some(s) => s.wait_next_pool_event().await, None => std::future::pending().await } } => match ev { Some(e) => ActorInput::PoolEvent(e), None => continue },
                _ = cancel_notify.notified() => { cancel_specifier(&mut specifier, &proxy, config.conversation_id.as_deref()); continue; }
            };
            let scoped_conv = config.conversation_id.clone();
            let conv = scoped_conv.as_deref();
            match next {
                ActorInput::PoolEvent(ev) => {
                    let Some(spec) = specifier.as_mut() else { continue; };
                    let (on_delta, settings) = (make_delta_cb(&proxy, scoped_conv.clone()), load_settings_checked(&config_path).unwrap_or_default());
                    let (p, b) = parse_model_ref(&settings.specifier_model, settings.active_provider());
                    tokio::select! {
                        biased;
                        _ = cancel_notify.notified() => cancel_specifier(&mut specifier, &proxy, conv),
                        res = spec.handle_background_event(ev, Some(on_delta)) => match res {
                            Ok(Some(o)) => deliver_turn_outcome(&proxy, conv, o), Ok(None) => {}
                            Err(e) => send_spec_err(&proxy, conv, p.to_string(), b.to_string(), e.to_string(), None),
                        }
                    }
                }
                ActorInput::Command(ActorMsg::SwitchConversation(new_cfg)) => { if let Some(mut s) = specifier.take() { s.shutdown(); } config = *new_cfg; }
                ActorInput::Command(ActorMsg::UpdateConfig(new_cfg)) => { config = *new_cfg; reload_specifier_runtime(&mut specifier, &config, &config_path, &session_usage); }
                ActorInput::Command(ActorMsg::ReloadSettings) => reload_specifier_runtime(&mut specifier, &config, &config_path, &session_usage),
                ActorInput::Command(ActorMsg::SteerExecutor { probe_name, target, text }) => {
                    let Some(spec) = specifier.as_mut() else { send_scoped(&proxy, conv, UiUpdate::WorkerError(format!("No active Executor for Probe '{probe_name}'."))); continue; };
                    match spec.steer_executor(&probe_name, &format!("[Direct User Steering]: {text}")) {
                        Ok(SendOutcome::DeliveredResumed) => send_scoped(&proxy, conv, UiUpdate::ThreadMessageDone { target, reply: format!("Delivered steering to Executor '{probe_name}' (resumed).") }),
                        Ok(SendOutcome::Queued { seq }) => send_scoped(&proxy, conv, UiUpdate::ThreadMessageDone { target, reply: format!("Queued steering #{seq} for Executor '{probe_name}' (delivers before next turn).") }),
                        Err(e) => send_scoped(&proxy, conv, UiUpdate::WorkerError(format!("Failed to steer '{probe_name}': {e:#}"))),
                    }
                }
                ActorInput::Command(cmd) => {
                    let settings = match load_settings_checked(&config_path) { Ok(s) => s, Err(e) => { send_scoped(&proxy, conv, UiUpdate::WorkerError(e)); continue; } };
                    if specifier.is_none() {
                        match build_specifier_instance(&config, &settings, &session_usage, &approver, &proxy) {
                            Ok(s) => specifier = Some(s),
                            Err((prov, bare, err)) => {
                                let retry = match cmd {
                                    ActorMsg::SendUserMessage { text, .. } => Some(RetryableAction::SendUserMessage(text)),
                                    ActorMsg::AnswerPendingQuestion { question, answer } => Some(RetryableAction::AnswerPendingQuestion { question, answer }),
                                    _ => None,
                                };
                                send_spec_err(&proxy, conv, prov, bare, err, retry); continue;
                            }
                        }
                    }
                    let (p, b) = parse_model_ref(&settings.specifier_model, settings.active_provider());
                    let (spec_prov, spec_bare, on_delta) = (p.to_string(), b.to_string(), make_delta_cb(&proxy, scoped_conv.clone()));
                    match cmd {
                        ActorMsg::SendUserMessage { text, sent_ms } => {
                            send_scoped(&proxy, conv, UiUpdate::SpecifierPhase(SpecifierPhase::Thinking));
                            let spec = specifier.as_mut().expect("initialized");
                            tokio::select! {
                                biased;
                                _ = cancel_notify.notified() => cancel_specifier(&mut specifier, &proxy, conv),
                                res = spec.run_user_message_at(&text, sent_ms, &[], Some(on_delta)) => match res {
                                    Ok(o) => deliver_turn_outcome(&proxy, conv, o),
                                    Err(e) => send_spec_err(&proxy, conv, spec_prov, spec_bare, e.to_string(), Some(RetryableAction::SendUserMessage(text))),
                                }
                            }
                        }
                        ActorMsg::AnswerPendingQuestion { question, answer } => {
                            send_scoped(&proxy, conv, UiUpdate::SpecifierPhase(SpecifierPhase::Thinking));
                            let (cid_str, spec) = (config.conversation_id.clone().unwrap_or_else(|| "tui".into()), specifier.as_mut().expect("initialized"));
                            let (train_path, proj_name) = (spec.config().training_jsonl_path(), spec.config().project_name.clone());
                            match spec.ingest_user_answer(&question, &answer, None, Some(&train_path), &proj_name, &cid_str).await {
                                Ok(ts) => {
                                    let (cfg_r, set_r, rag_r) = (spec.config().clone(), settings.clone(), Arc::clone(&shared_rag));
                                    let rec = RagRecord { project: proj_name, chat_id: cid_str, prompt: ts.question.clone(), verdict: ts.response.clone(), reasoning: ts.note.clone().unwrap_or_default(), source: "specifier_qa".into(), media_paths: ts.media_paths.clone() };
                                    tokio::task::spawn_blocking(move || index_rag_realtime(&rag_r, &cfg_r, &set_r, &rec));
                                    tokio::select! {
                                        biased;
                                        _ = cancel_notify.notified() => cancel_specifier(&mut specifier, &proxy, conv),
                                        res = spec.continue_after_answer(Some(on_delta)) => match res {
                                            Ok(o) => deliver_turn_outcome(&proxy, conv, o),
                                            Err(e) => send_spec_err(&proxy, conv, spec_prov, spec_bare, e.to_string(), Some(RetryableAction::AnswerPendingQuestion { question, answer })),
                                        }
                                    }
                                }
                                Err(e) => send_spec_err(&proxy, conv, spec_prov, spec_bare, e.to_string(), Some(RetryableAction::AnswerPendingQuestion { question, answer })),
                            }
                        }
                        ActorMsg::ResolveEscalation { escalation, resolution, reasoning } => {
                            let cid_str = config.conversation_id.clone().unwrap_or_else(|| "tui".into());
                            match specifier.as_mut().expect("initialized").resolve_judge_escalation(&escalation, &resolution, &reasoning, &shared_rag, &cid_str).await {
                                Ok(msg) => send_scoped(&proxy, conv, UiUpdate::PhaseMilestone(format!("⚠ {msg}"))),
                                Err(e) => send_scoped(&proxy, conv, UiUpdate::WorkerError(format!("Escalation failed: {e:#}"))),
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        if let Some(mut s) = specifier.take() { s.shutdown(); }
    });
    tx
}

/// Spawns off-thread utility commands that never block or mutate the active `Specifier` conversation.
pub(crate) fn spawn_utility_command(
    rt: &tokio::runtime::Handle, cmd: UiCommand, config: MochiConfig, config_path: PathBuf,
    proxy: AppProxy, session_usage: Arc<Mutex<TokenUsageTotals>>,
) -> tokio::task::JoinHandle<()> {
    rt.spawn(async move {
        let scoped_conv = config.conversation_id.clone();
        let settings = match load_settings_checked(&config_path) { Ok(s) => s, Err(e) => { send_scoped(&proxy, scoped_conv.as_deref(), UiUpdate::WorkerError(e)); return; } };
        match cmd {
            UiCommand::RunSetupBootstrap => {
                let (data_dir, px) = (UserSettings::data_dir(), proxy.clone());
                let res = tokio::task::spawn_blocking(move || bootstrap_resources(&config_path, &data_dir, &settings, false, &mut |m| { let _ = px.send(UiUpdate::SetupProgress(m.into())); })).await;
                let _ = proxy.send(match join_anyhow(res, "Bootstrap") { Ok(r) => UiUpdate::SetupFinished(r), Err(e) => UiUpdate::SetupProgress(format!("Bootstrap failed: {e}")) });
            }
            UiCommand::RefreshReadiness => {
                let data_dir = UserSettings::data_dir();
                if let Ok(r) = tokio::task::spawn_blocking(move || crate::setup::check_readiness(&config_path, &data_dir, &settings)).await { let _ = proxy.send(UiUpdate::ReadinessLoaded(r)); }
            }
            UiCommand::RefreshExtData { rev } => {
                let (ws, data_dir) = (config.workspace_dir.clone(), UserSettings::data_dir());
                if let Ok((rows, git_commits)) = tokio::task::spawn_blocking(move || crate::tui_views_extra::load_ext_snapshot(&ws, &config_path, &data_dir)).await { let _ = proxy.send(UiUpdate::ExtDataLoaded { rev, rows, git_commits }); }
            }
            UiCommand::SyncExtensions { ok_prefix, rev } => {
                let (ws, data_dir, cp2) = (config.workspace_dir.clone(), UserSettings::data_dir(), config_path.clone());
                let res = tokio::task::spawn_blocking(move || {
                    let summary = crate::ext_store::sync_from_settings(&ws, &data_dir, &settings).map(|rep| match ok_prefix {
                        Some(m) => format!("{m} · {}", rep.summary()), None => format!("Extensions sync: {}", rep.summary()),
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
                if let Ok(items) = tokio::task::spawn_blocking(move || crate::tui_sessions::load_all_sessions(&data_dir, pid.as_deref(), cid.as_deref())).await { let _ = proxy.send(UiUpdate::SessionsLoaded(items)); }
            }
            UiCommand::LoadStats { range, project_only } => {
                let (data_dir, filter) = (UserSettings::data_dir(), usage_filter_for(&config, range, project_only));
                let res = tokio::task::spawn_blocking(move || crate::usage_stats::load_usage_report(&data_dir, filter)).await;
                let _ = proxy.send(UiUpdate::StatsLoaded(join_anyhow(res, "stats task").map(Box::new)));
            }
            UiCommand::ExportStatsCard { range, project_only, open_after } => {
                let (data_dir, filter) = (UserSettings::data_dir(), usage_filter_for(&config, range, project_only));
                let res = tokio::task::spawn_blocking(move || -> anyhow::Result<PathBuf> {
                    let rep = crate::usage_stats::load_usage_report(&data_dir, filter)?;
                    let saved = crate::usage_card::export_share_card(&rep, &data_dir.join("exports").join(format!("mochi-usage-{}.svg", rep.range.short_label().to_ascii_lowercase())))?;
                    if open_after { open::that(&saved)?; } Ok(saved)
                }).await;
                let _ = proxy.send(UiUpdate::StatsExported(join_anyhow(res, "export task")));
            }
            UiCommand::LoadLatestReport => {
                let cdir = config.conversation_dir.clone();
                let res = tokio::task::spawn_blocking(move || crate::report::load_latest_walkthrough(&cdir)).await;
                send_scoped(&proxy, scoped_conv.as_deref(), UiUpdate::ReportLoaded(join_anyhow(res, "report load").map(|o| o.map(Box::new))));
            }
            UiCommand::VerifyLatestReport => {
                let cdir = config.conversation_dir.clone();
                let res = match join_anyhow(tokio::task::spawn_blocking(move || crate::report::load_latest_walkthrough(&cdir)).await, "report verify") {
                    Ok(Some(rep)) => crate::report::verify_walkthrough_live(&rep, &config.probes_dir(), &config.cache_dir, config.sandbox_enabled).await.map_err(|e| format!("{e:#}")),
                    Ok(None) => Err("No walkthrough report found for this conversation.".into()), Err(e) => Err(e),
                };
                send_scoped(&proxy, scoped_conv.as_deref(), UiUpdate::ReportVerified(res));
            }
            UiCommand::ExportLatestReport => {
                let (cdir, data_dir) = (config.conversation_dir.clone(), UserSettings::data_dir());
                let res = tokio::task::spawn_blocking(move || -> anyhow::Result<PathBuf> {
                    let Some(rep) = crate::report::load_latest_walkthrough(&cdir)? else { anyhow::bail!("No walkthrough report found for this conversation."); };
                    crate::report::export_walkthrough(&rep, &data_dir.join("exports").join(format!("{}.html", rep.run_id)))
                }).await;
                send_scoped(&proxy, scoped_conv.as_deref(), UiUpdate::ReportExported(join_anyhow(res, "report export")));
            }
            UiCommand::OpenPath(path) => if let Ok(Err(e)) = tokio::task::spawn_blocking(move || open::that(&path).map_err(|e| format!("Failed to open {}: {e}", path.display()))).await { send_scoped(&proxy, scoped_conv.as_deref(), UiUpdate::WorkerError(e)); },
            UiCommand::ToggleProjectNetwork => {
                let (pdir, pid_opt, cur_proj_net) = (config.project_data_dir.clone(), config.project_id.clone(), config.project_allow_network);
                let res = tokio::task::spawn_blocking(move || -> anyhow::Result<bool> {
                    let Some(pid) = pid_opt else { anyhow::bail!("No active project to update network policy."); };
                    let Some(store) = SessionStore::from_project_data_dir(&pdir) else { anyhow::bail!("Cannot locate session store for project."); };
                    let next = !cur_proj_net; store.set_project_allow_network(&pid, next)?; Ok(next)
                }).await;
                let _ = proxy.send(UiUpdate::NetworkAllowanceUpdated(join_anyhow(res, "network toggle")));
            }
            UiCommand::RunOAuthLogin { cancel } => {
                let px = proxy.clone();
                let res = crate::auth::run_device_login(None, Some(&cancel), &move |url: &str, code: &str| { crate::auth::open_browser(url); let _ = px.send(UiUpdate::OAuthCode(url.to_string(), code.to_string())); }).await.map_err(|e| e.to_string());
                let _ = proxy.send(UiUpdate::OAuthDone(res));
            }
            UiCommand::FetchCatalog(provs) => {
                let models = crate::models_cache::fetch_catalogs_for_providers(&provs).await;
                if !models.is_empty() { let _ = proxy.send(UiUpdate::SetupCatalogLoaded(models)); }
            }
            UiCommand::ManageChat(act) => {
                let res = tokio::task::spawn_blocking(move || handle_tui_chat_action(act, &config, &settings)).await;
                let _ = proxy.send(match join_anyhow(res, "Conversation action") { Ok(u) => u, Err(e) => UiUpdate::WorkerError(e) });
            }
            UiCommand::RunLearn { focus, rev } => {
                let (p, b) = parse_model_ref(&settings.specifier_model, settings.active_provider());
                let Some(chain) = ProviderChainClient::from_settings(&settings, None) else {
                    send_spec_err(&proxy, scoped_conv.as_deref(), p.to_string(), b.to_string(), format!("No credentials configured for {}. Sign in or switch model/profile.", UserSettings::provider_label_for(p)), None); return;
                };
                let run_cfg = config.with_settings(&settings);
                match crate::ext_maintainer::run_learn_from_conversation(&run_cfg, make_logged_llm(chain, session_usage, &run_cfg), focus.as_deref()).await {
                    Ok(summary) => {
                        send_scoped(&proxy, scoped_conv.as_deref(), UiUpdate::PhaseMilestone(format!("✦ /learn: {summary}")));
                        let (ws, data_dir, cp2) = (run_cfg.workspace_dir.clone(), UserSettings::data_dir(), config_path.clone());
                        if let Ok((rows, git_commits)) = tokio::task::spawn_blocking(move || crate::tui_views_extra::load_ext_snapshot(&ws, &cp2, &data_dir)).await { let _ = proxy.send(UiUpdate::ExtDataLoaded { rev: rev.wrapping_add(1), rows, git_commits }); }
                    }
                    Err(e) => send_scoped(&proxy, scoped_conv.as_deref(), UiUpdate::WorkerError(format!("/learn failed: {e:#}"))),
                }
            }
            _ => {}
        }
    })
}
