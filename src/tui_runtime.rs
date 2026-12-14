use crate::bench_metrics::{CountingLlmClient, TokenUsageTotals};
use crate::bg_worker::{BgMsg, RagRecord, SharedRag, index_rag_realtime, resolve_user_escalation};
use crate::clone::{CloneBackend, OptiqCloneClient};
use crate::companion::Companion;
use crate::config::{MochiConfig, ModelRole, UserSettings, parse_model_ref};
use crate::llm::LlmClient;
use crate::provider_chain::ProviderChainClient;
use crate::sandbox::{PermissionApprover, PermissionDecision, PermissionRequest};
use crate::session::SessionStore;
use crate::session_cli::handle_tui_chat_action;
use crate::setup::bootstrap_resources;
use crate::tui_modals::PendingPermissionView;
use crate::tui_state::{
    CompanionPhase, PendingProviderError, RetryableAction, ThreadTarget, UiCommand, UiUpdate,
};
use async_trait::async_trait;
use opentui::prelude::AppProxy;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use tokio::sync::{Mutex as AsyncMutex, mpsc, oneshot};

fn send_scoped(proxy: &AppProxy, conv_id: Option<&str>, upd: UiUpdate) {
    let wrapped = match conv_id {
        Some(id) => UiUpdate::Scoped {
            conv_id: id.to_string(),
            inner: Box::new(upd),
        },
        None => upd,
    };
    let _ = proxy.send(wrapped);
}

pub(crate) struct TuiPermissionApprover {
    pub proxy: AppProxy,
    pub prompt_tx: mpsc::UnboundedSender<oneshot::Sender<PermissionDecision>>,
    pub store: Option<SessionStore>,
    pub project_id: Option<String>,
    pub conversation_id: Option<String>,
}

#[async_trait]
impl PermissionApprover for TuiPermissionApprover {
    async fn approve(&self, req: &PermissionRequest) -> PermissionDecision {
        let (tx, rx) = oneshot::channel();
        let _ = self
            .proxy
            .send(UiUpdate::PermissionNeeded(PendingPermissionView {
                paths: req.outside_paths.clone(),
                command: req.command.clone(),
                reason: req.reason.clone(),
            }));
        if self.prompt_tx.send(tx).is_err() {
            return PermissionDecision::Deny;
        }
        let dec = rx.await.unwrap_or(PermissionDecision::Deny);
        if let Some(store) = &self.store
            && let Some(pid) = &self.project_id
        {
            match dec {
                PermissionDecision::AllowForProject => {
                    for p in &req.outside_paths {
                        let _ = store.add_project_allowed_path(pid, p.clone());
                    }
                }
                PermissionDecision::AllowForConversation => {
                    if let Some(cid) = &self.conversation_id {
                        for p in &req.outside_paths {
                            let _ = store.add_conversation_allowed_path(pid, cid, p.clone());
                        }
                    }
                }
                _ => {}
            }
        }
        dec
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn spawn_ui_command(
    rt: &tokio::runtime::Handle,
    cmd: UiCommand,
    config: MochiConfig,
    config_path: PathBuf,
    proxy: AppProxy,
    shared_rag: SharedRag,
    bg_spec_tx: Option<mpsc::UnboundedSender<BgMsg>>,
    session_usage: Arc<Mutex<TokenUsageTotals>>,
    companion_lock: Arc<AsyncMutex<()>>,
) -> tokio::task::JoinHandle<()> {
    rt.spawn(async move {
        let settings = UserSettings::load_from(&config_path).unwrap_or_default();
        if let UiCommand::RunSetupBootstrap = cmd {
            let (data_dir, px) = (UserSettings::data_dir(), proxy.clone());
            match tokio::task::spawn_blocking(move || {
                bootstrap_resources(&config_path, &data_dir, &settings, false, &mut |m| {
                    let _ = px.send(UiUpdate::SetupProgress(m.into()));
                })
            })
            .await
            {
                Ok(Ok(r)) => {
                    let _ = proxy.send(UiUpdate::SetupFinished(r));
                }
                Ok(Err(e)) => {
                    let _ = proxy.send(UiUpdate::SetupProgress(format!("Bootstrap failed: {e:#}")));
                }
                Err(e) => {
                    let _ = proxy.send(UiUpdate::SetupProgress(format!("Bootstrap panicked: {e}")));
                }
            }
            return;
        }
        if let UiCommand::RunOAuthLogin { cancel } = cmd {
            let px = proxy.clone();
            let result = crate::auth::run_device_login(
                None,
                Some(&cancel),
                &move |url: &str, code: &str| {
                    crate::auth::open_browser(url);
                    let _ = px.send(UiUpdate::OAuthCode(url.to_string(), code.to_string()));
                },
            )
            .await
            .map_err(|e| e.to_string());
            let _ = proxy.send(UiUpdate::OAuthDone(result));
            return;
        }
        if let UiCommand::FetchCatalog(provs) = cmd {
            let models = crate::models_cache::fetch_catalogs_for_providers(&provs).await;
            if !models.is_empty() {
                let _ = proxy.send(UiUpdate::SetupCatalogLoaded(models));
            }
            return;
        }
        if let UiCommand::ManageChat(act) = cmd {
            let _ = proxy.send(match handle_tui_chat_action(act, &config, &settings) {
                Ok(u) => u,
                Err(e) => UiUpdate::WorkerError(e.to_string()),
            });
            return;
        }
        if let UiCommand::ProviderSwitched = cmd {
            if let Some(btx) = bg_spec_tx {
                let _ = btx.send(BgMsg::ReloadSettings);
            }
            return;
        }
        if let UiCommand::RetrySpecifierTurn { turn_summary } = cmd {
            if let Some(btx) = bg_spec_tx {
                let _ = btx.send(BgMsg::ReloadSettings);
                let _ = btx.send(BgMsg::SpecifierTurn {
                    config: config.with_settings(&settings),
                    turn_summary,
                    from: "companion".into(),
                    sent_ms: crate::llm::now_unix_ms(),
                });
            }
            return;
        }
        if let UiCommand::SendThreadMessage { target, text, sent_ms } = cmd {
            let conv_id_ref = config.conversation_id.clone();
            match &target {
                ThreadTarget::Specifier => {
                    if let Some(btx) = bg_spec_tx {
                        let _ = btx.send(BgMsg::SpecifierTurn {
                            config: config.with_settings(&settings),
                            turn_summary: format!("[Direct User Steering]: {text}"),
                            from: "user".into(),
                            sent_ms,
                        });
                        send_scoped(
                            &proxy,
                            conv_id_ref.as_deref(),
                            UiUpdate::ThreadMessageDone {
                                target,
                                reply: "Delivered direct steering note to Specifier.".into(),
                            },
                        );
                    } else {
                        send_scoped(
                            &proxy,
                            conv_id_ref.as_deref(),
                            UiUpdate::WorkerError("Specifier worker unavailable.".into()),
                        );
                    }
                    return;
                }
                ThreadTarget::Executor { slug } => {
                    let slug_s = slug.clone();
                    if let Some(btx) = bg_spec_tx {
                        let _ = btx.send(BgMsg::ResumeExecutor {
                            config: config.with_settings(&settings),
                            probe_name: slug_s.clone(),
                            note: format!("[Direct User Steering]: {text}"),
                        });
                        send_scoped(
                            &proxy,
                            conv_id_ref.as_deref(),
                            UiUpdate::ThreadMessageDone {
                                target,
                                reply: format!("Delivered direct steering note to Executor ({slug_s})."),
                            },
                        );
                    } else {
                        send_scoped(
                            &proxy,
                            conv_id_ref.as_deref(),
                            UiUpdate::WorkerError("Executor worker unavailable.".into()),
                        );
                    }
                    return;
                }
                ThreadTarget::ProjectFact => {
                    let (res_prov, _) =
                        parse_model_ref(&settings.research_model, settings.active_provider());
                    let Some(llm_client) =
                        ProviderChainClient::from_settings_in_workspace(&settings, None, &config.workspace_dir)
                    else {
                        send_scoped(
                            &proxy,
                            conv_id_ref.as_deref(),
                            UiUpdate::WorkerError(format!(
                                "No credentials configured for {} (Project Fact Agent).",
                                UserSettings::provider_label_for(res_prov)
                            )),
                        );
                        return;
                    };
                    let counting = Arc::new(CountingLlmClient::new(Arc::new(llm_client)));
                    let run_cfg = config.with_settings(&settings);
                    let mut agent = crate::research::ProjectFactAgent::new(&run_cfg, counting);
                    match agent.ask_at(&text, "user", sent_ms).await {
                        Ok(reply) => send_scoped(
                            &proxy,
                            conv_id_ref.as_deref(),
                            UiUpdate::ThreadMessageDone { target, reply },
                        ),
                        Err(e) => send_scoped(
                            &proxy,
                            conv_id_ref.as_deref(),
                            UiUpdate::WorkerError(format!("Project Fact Agent error: {e:#}")),
                        ),
                    }
                    return;
                }
                ThreadTarget::ProbeWorker { .. } => {
                    send_scoped(
                        &proxy,
                        conv_id_ref.as_deref(),
                        UiUpdate::WorkerError(
                            "Completed Probe worker thread is read-only; steer Specifier or Executor instead."
                                .into(),
                        ),
                    );
                    return;
                }
                ThreadTarget::Companion => {
                    return;
                }
            }
        }
        let (comp_prov, comp_bare) =
            parse_model_ref(&settings.companion_model, settings.active_provider());
        let (comp_prov, comp_bare) = (comp_prov.to_string(), comp_bare.to_string());
        let scoped_conv = config.conversation_id.clone();
        let Some(chain) =
            ProviderChainClient::from_settings_in_workspace(&settings, None, &config.workspace_dir)
        else {
            let _ = proxy.send(UiUpdate::ProviderError(PendingProviderError {
                role: ModelRole::Companion,
                provider: comp_prov.clone(),
                model: comp_bare,
                error: format!(
                    "No credentials configured for {}. Sign in or switch model/profile.",
                    UserSettings::provider_label_for(&comp_prov)
                ),
                retry_action: match cmd {
                    UiCommand::SendUserMessage { text, .. } => {
                        Some(RetryableAction::SendUserMessage(text))
                    }
                    UiCommand::AnswerPendingQuestion { question, answer } => {
                        Some(RetryableAction::AnswerPendingQuestion { question, answer })
                    }
                    _ => None,
                },
            }));
            return;
        };
        let config = config.with_settings(&settings);
        let llm: Arc<dyn LlmClient> = Arc::new(CountingLlmClient::with_shared(
            Arc::new(chain),
            session_usage,
        ));
        let clone_opt: Option<Arc<dyn CloneBackend>> = Some(Arc::new(OptiqCloneClient::new(
            config.clone_url.clone(),
            config.clone_model.clone(),
            config.clone_adapter.clone(),
        )));
        let conv_id = config
            .conversation_id
            .clone()
            .unwrap_or_else(|| "tui".into());
        match cmd {
            UiCommand::SendUserMessage { text, sent_ms } => {
                let _turn_guard = companion_lock.lock().await;
                let mut orch = Companion::new(config.clone(), llm, clone_opt);
                send_scoped(
                    &proxy,
                    scoped_conv.as_deref(),
                    UiUpdate::CompanionPhase(CompanionPhase::Acknowledging),
                );
                let (stream_px, stream_conv) = (proxy.clone(), scoped_conv.clone());
                let on_delta = Arc::new(move |delta: &str| {
                    send_scoped(
                        &stream_px,
                        stream_conv.as_deref(),
                        UiUpdate::ChatStreamDelta(delta.to_string()),
                    );
                });
                let on_forward: Option<Arc<dyn Fn(String) + Send + Sync>> = bg_spec_tx.map(|btx| {
                    let (fwd_px, fwd_conv, fwd_cfg) =
                        (proxy.clone(), scoped_conv.clone(), config.clone());
                    Arc::new(move |msg: String| {
                        send_scoped(
                            &fwd_px,
                            fwd_conv.as_deref(),
                            UiUpdate::TurnForwarded(msg.clone()),
                        );
                        let _ = btx.send(BgMsg::SpecifierTurn {
                            config: fwd_cfg.clone(),
                            turn_summary: msg,
                            from: "companion".into(),
                            sent_ms: crate::llm::now_unix_ms(),
                        });
                    }) as Arc<dyn Fn(String) + Send + Sync>
                });
                match orch
                    .handle_user_message_at(&text, sent_ms, Some(on_delta), on_forward)
                    .await
                {
                    Ok(outcome) => {
                        if let Some(reply) = outcome.reply {
                            send_scoped(
                                &proxy,
                                scoped_conv.as_deref(),
                                UiUpdate::ChatLine(format!("Companion: {reply}")),
                            );
                        }
                        if let Some(q) = outcome.question {
                            send_scoped(&proxy, scoped_conv.as_deref(), UiUpdate::QuestionReady(q));
                        } else if !outcome.forwarded_requirements.is_empty() {
                            send_scoped(
                                &proxy,
                                scoped_conv.as_deref(),
                                UiUpdate::CompanionPhase(CompanionPhase::DraftingQuestion),
                            );
                            match orch.draft_next_question().await {
                                Ok(q) => {
                                    send_scoped(
                                        &proxy,
                                        scoped_conv.as_deref(),
                                        UiUpdate::QuestionReady(q),
                                    );
                                }
                                Err(e) => {
                                    send_scoped(
                                        &proxy,
                                        scoped_conv.as_deref(),
                                        UiUpdate::ProviderError(PendingProviderError {
                                            role: ModelRole::Companion,
                                            provider: comp_prov,
                                            model: comp_bare,
                                            error: e.to_string(),
                                            retry_action: None,
                                        }),
                                    );
                                }
                            }
                        } else {
                            send_scoped(
                                &proxy,
                                scoped_conv.as_deref(),
                                UiUpdate::CompanionPhase(CompanionPhase::Idle),
                            );
                        }
                    }
                    Err(e) => {
                        send_scoped(
                            &proxy,
                            scoped_conv.as_deref(),
                            UiUpdate::ProviderError(PendingProviderError {
                                role: ModelRole::Companion,
                                provider: comp_prov,
                                model: comp_bare,
                                error: e.to_string(),
                                retry_action: Some(RetryableAction::SendUserMessage(text)),
                            }),
                        );
                    }
                }
            }
            UiCommand::AnswerPendingQuestion { question, answer } => {
                let _turn_guard = companion_lock.lock().await;
                let mut orch = Companion::new(config.clone(), llm, clone_opt);
                send_scoped(
                    &proxy,
                    scoped_conv.as_deref(),
                    UiUpdate::CompanionPhase(CompanionPhase::DraftingQuestion),
                );
                match orch
                    .ingest_user_answer(
                        &question,
                        &answer,
                        None,
                        Some(&config.training_jsonl_path()),
                        &config.project_name,
                        &conv_id,
                    )
                    .await
                {
                    Ok(ts) => {
                        let (cfg_r, set_r, rag_r) =
                            (config.clone(), settings.clone(), Arc::clone(&shared_rag));
                        let rec = RagRecord {
                            project: config.project_name.clone(),
                            chat_id: conv_id.clone(),
                            prompt: ts.question.clone(),
                            verdict: ts.response.clone(),
                            reasoning: ts.note.clone().unwrap_or_default(),
                            source: "companion_qa".into(),
                            media_paths: ts.media_paths.clone(),
                        };
                        tokio::task::spawn_blocking(move || {
                            index_rag_realtime(&rag_r, &cfg_r, &set_r, &rec);
                        });
                        if orch.has_active_requirement() {
                            send_scoped(
                                &proxy,
                                scoped_conv.as_deref(),
                                UiUpdate::TurnForwarded(ts.message_for_specifier.clone()),
                            );
                            if let Some(btx) = bg_spec_tx {
                                let _ = btx.send(BgMsg::SpecifierTurn {
                                    config: config.clone(),
                                    turn_summary: ts.message_for_specifier,
                                    from: "companion".into(),
                                    sent_ms: crate::llm::now_unix_ms(),
                                });
                            }
                        }
                        match orch.draft_next_question().await {
                            Ok(next_q) => {
                                send_scoped(
                                    &proxy,
                                    scoped_conv.as_deref(),
                                    UiUpdate::QuestionReady(next_q),
                                );
                            }
                            Err(e) => {
                                send_scoped(
                                    &proxy,
                                    scoped_conv.as_deref(),
                                    UiUpdate::ProviderError(PendingProviderError {
                                        role: ModelRole::Companion,
                                        provider: comp_prov,
                                        model: comp_bare,
                                        error: e.to_string(),
                                        retry_action: None,
                                    }),
                                );
                            }
                        }
                    }
                    Err(e) => {
                        send_scoped(
                            &proxy,
                            scoped_conv.as_deref(),
                            UiUpdate::ProviderError(PendingProviderError {
                                role: ModelRole::Companion,
                                provider: comp_prov,
                                model: comp_bare,
                                error: e.to_string(),
                                retry_action: Some(RetryableAction::AnswerPendingQuestion {
                                    question,
                                    answer,
                                }),
                            }),
                        );
                    }
                }
            }
            UiCommand::ResolveEscalation {
                escalation,
                resolution,
                reasoning,
            } => {
                let msg = resolve_user_escalation(
                    &config,
                    &settings,
                    llm.as_ref(),
                    &shared_rag,
                    &conv_id,
                    &escalation,
                    &resolution,
                    &reasoning,
                    bg_spec_tx.as_ref(),
                )
                .await;
                send_scoped(
                    &proxy,
                    scoped_conv.as_deref(),
                    UiUpdate::PhaseMilestone(format!("⚠ {msg}")),
                );
            }
            UiCommand::ManageChat(_)
            | UiCommand::ReplyPermission(_)
            | UiCommand::RunSetupBootstrap
            | UiCommand::RunOAuthLogin { .. }
            | UiCommand::FetchCatalog(_)
            | UiCommand::ProviderSwitched
            | UiCommand::CancelActiveWork
            | UiCommand::RetrySpecifierTurn { .. }
            | UiCommand::SendThreadMessage { .. } => {}
        }
    })
}
