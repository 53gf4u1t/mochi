use crate::{
    archive::is_conversation_archived, banner::CliFmt, config::{MochiConfig, UserSettings},
    ledger::LivingLedger, session::{ConversationMeta, ProjectMeta, SessionStore},
    tui_modals::hydrate_companion_session_with_meta, tui_state::{ChatUiAction, UiUpdate},
};
use anyhow::{Context, Result};
use clap::Subcommand;
use std::path::{Path, PathBuf};

#[derive(Subcommand)]
pub enum ChatCommands {
    #[command(about = "List conversations in this project (active conversation marked *)")] List,
    #[command(about = "Create a new isolated conversation and set it active")] New { #[arg(long)] title: Option<String> },
    #[command(visible_alias = "use", about = "Switch active conversation by ID, unique ID prefix, or title")] Switch { query: String },
    #[command(about = "Rename a conversation by ID, unique ID prefix, or title")] Rename { query: String, title: String },
    #[command(visible_alias = "rm", about = "Delete a conversation and all of its sub-conversations, assets, probes, and scratchpads")] Delete { query: String },
    #[command(about = "Show conversation details, paths, and registered sub-conversations")] Show { query: Option<String> },
    #[command(about = "Copy an input image or asset file into the conversation's assets/ folder")] Attach { file: PathBuf, #[arg(long)] conv: Option<String> },
    #[command(about = "Grant an outside filesystem path to this conversation or project sandbox")] Allow { path: PathBuf, #[arg(long)] project: bool, #[arg(long)] conv: Option<String> },
}

#[derive(Subcommand)]
pub enum ProjectCommands {
    #[command(about = "List known projects in Mochi's app data store")] List,
    #[command(about = "Show the current workspace's project metadata and paths")] Show,
    #[command(about = "Rename the current workspace's project display name")] Rename { name: String },
    #[command(about = "Delete a project entry and its conversations from Mochi app data (never deletes source code)")] Delete { project_id: String },
}

pub fn resolve_session_for_run(store: &SessionStore, workspace: &Path, new_conv: bool, resume: Option<&str>) -> Result<(ProjectMeta, ConversationMeta)> {
    let _ = crate::worktree::ensure_workspace_git_repo(workspace);
    let proj = store.ensure_project(workspace)?;
    let conv = if new_conv { store.create_conversation(&proj.id, None)? } else if let Some(q) = resume { store.switch_conversation(&proj.id, q)? } else { store.get_or_create_active_conversation(&proj.id)? };
    Ok((store.load_project(&proj.id)?, conv))
}
fn target_conv(store: &SessionStore, pid: &str, q: Option<&str>) -> Result<ConversationMeta> { match q { Some(q) => store.resolve_conversation(pid, q), None => store.get_or_create_active_conversation(pid) } }

pub fn run_chat_cmd(store: &SessionStore, workspace: &Path, action: ChatCommands) -> Result<()> {
    let (f, proj) = (CliFmt::auto(), store.ensure_project(workspace)?);
    match action {
        ChatCommands::List => {
            let convs = store.list_conversations(&proj.id)?; f.heading(&format!("Conversations · {}", proj.name));
            if convs.is_empty() { f.info("No conversations yet — run `mochi chat new` or launch `mochi`."); }
            for c in convs {
                let mark = if proj.active_conversation_id.as_deref() == Some(&c.id) { format!("{}●{}", f.green, f.reset) } else { format!("{}○{}", f.dim, f.reset) };
                let arch = if is_conversation_archived(store, &proj.id, &c.id) { format!(" {}[archived]{}", f.dim, f.reset) } else { String::new() };
                println!("  {mark} {:<16} {}{}{} {}({} sub){}{arch}", c.id, f.bold, c.title, f.reset, f.dim, c.subconversations.len(), f.reset);
            } println!();
        }
        ChatCommands::New { title } => { let c = store.create_conversation(&proj.id, title.as_deref())?; f.ok(format!("Created conversation {} ({})", c.id, c.title)); }
        ChatCommands::Switch { query } => { let c = store.switch_conversation(&proj.id, &query)?; f.ok(format!("Switched to {} ({})", c.id, c.title)); }
        ChatCommands::Rename { query, title } => { let c = store.rename_conversation(&proj.id, &query, &title)?; f.ok(format!("Renamed {} → {}", c.id, c.title)); }
        ChatCommands::Delete { query } => { let (c, u) = (store.delete_conversation(&proj.id, &query)?, store.load_project(&proj.id)?); f.ok(format!("Deleted {} ({}) · active: {}", c.id, c.title, u.active_conversation_id.as_deref().unwrap_or("none"))); }
        ChatCommands::Show { query } => {
            let c = target_conv(store, &proj.id, query.as_deref())?;
            f.heading(&format!("{} ({})", c.title, c.id)); f.kv("Project", format!("{} ({})", proj.name, proj.id));
            for (k, p) in [("Directory", store.conversation_dir(&proj.id, &c.id)), ("Scratchpad", store.conv_scratchpad_dir(&proj.id, &c.id)), ("Assets", store.conv_assets_dir(&proj.id, &c.id))] { f.kv(k, p.display()); }
            for p in &c.allowed_paths { f.kv("Allowed", p.display()); }
            for s in &c.subconversations { f.kv(&s.kind, format!("{} ({})", s.id, s.rel_path)); }
            println!();
        }
        ChatCommands::Attach { file, conv } => f.ok(format!("Attached {} → {}", file.display(), store.attach_asset(&proj.id, &target_conv(store, &proj.id, conv.as_deref())?.id, &file)?.display())),
        ChatCommands::Allow { path, project, conv } => {
            let (scope, id, n) = if project { let p = store.add_project_allowed_path(&proj.id, path.clone())?; ("project", p.id, p.allowed_paths.len()) }
                else { let c = store.add_conversation_allowed_path(&proj.id, &target_conv(store, &proj.id, conv.as_deref())?.id, path.clone())?; ("conversation", c.id, c.allowed_paths.len()) };
            f.ok(format!("Allowed {} for {scope} {id} ({n} total)", path.display()));
        }
    }
    Ok(())
}

pub fn run_project_cmd(store: &SessionStore, workspace: &Path, action: ProjectCommands) -> Result<()> {
    let f = CliFmt::auto();
    match action {
        ProjectCommands::List => {
            let list = store.list_projects()?; f.heading("Projects");
            if list.is_empty() { f.info("No projects stored yet."); }
            for p in list { println!("  {}{:<16}{} {:<18} {}{}{}", f.bold, p.name, f.reset, p.id, f.dim, p.root_path.display(), f.reset); }
            println!();
        }
        ProjectCommands::Show => {
            let p = store.ensure_project(workspace)?; f.heading(&format!("{} ({})", p.name, p.id));
            for (k, d) in [("Root", p.root_path.clone()), ("Data", store.project_dir(&p.id)), ("Scratchpad", store.project_scratchpad_dir(&p.id))] { f.kv(k, d.display()); }
            f.kv("Conversations", store.list_conversations(&p.id)?.len()); f.kv("Active", p.active_conversation_id.as_deref().unwrap_or("none"));
            for a in &p.allowed_paths { f.kv("Allowed", a.display()); } println!();
        }
        ProjectCommands::Rename { name } => { let u = store.rename_project(&store.ensure_project(workspace)?.id, &name)?; f.ok(format!("Renamed project {} → {}", u.id, u.name)); }
        ProjectCommands::Delete { project_id } => { store.delete_project(&project_id).context("delete project data")?; f.ok(format!("Deleted project data for '{project_id}' (source files untouched)")); }
    }
    Ok(())
}

pub fn handle_tui_chat_action(act: ChatUiAction, config: &MochiConfig, settings: &UserSettings) -> Result<UiUpdate> {
    let store = SessionStore::from_project_data_dir(&config.project_data_dir).unwrap_or_else(SessionStore::default_global);
    let (proj, cid) = (store.ensure_project(&config.workspace_dir)?, config.conversation_id.clone().unwrap_or_else(|| "default".into()));
    let reload = |p: &ProjectMeta, id: &str| -> Result<UiUpdate> {
        let next_cfg = MochiConfig::for_workspace(&p.root_path).with_settings(settings).with_global_user_store().with_conversation(&store, p, &store.load_conversation(&p.id, id)?);
        let (chat_lines, chat_timestamps, pending_question) = hydrate_companion_session_with_meta(&next_cfg, settings);
        Ok(UiUpdate::ConversationLoaded { ledger: LivingLedger::load(next_cfg.ledger_path()).unwrap_or_default(), config: Box::new(next_cfg), chat_lines, chat_timestamps, pending_question })
    };
    match act {
        ChatUiAction::List => Ok(UiUpdate::ChatLine(format!("Conversations:\n{}", store.list_conversations(&proj.id)?.into_iter().map(|c| format!(" {} {} | {} (sub={}){}", if proj.active_conversation_id.as_deref() == Some(&c.id) { "*" } else { " " }, c.id, c.title, c.subconversations.len(), if is_conversation_archived(&store, &proj.id, &c.id) { " [archived]" } else { "" })).collect::<Vec<_>>().join("\n")))),
        ChatUiAction::New(title) => reload(&proj, &store.create_conversation(&proj.id, title.as_deref())?.id),
        ChatUiAction::Switch(q) => reload(&proj, &store.switch_conversation(&proj.id, &q)?.id),
        ChatUiAction::Rename(t) => Ok(UiUpdate::ChatLine(format!("Renamed active conversation -> {}", store.rename_conversation(&proj.id, &cid, &t)?.title))),
        ChatUiAction::Delete(q) => { let _ = store.delete_conversation(&proj.id, &q)?; reload(&proj, &store.get_or_create_active_conversation(&proj.id)?.id) }
        ChatUiAction::Attach(p) => Ok(UiUpdate::ChatLine(format!("Attached -> {}", store.attach_asset(&proj.id, &cid, &p)?.display()))),
        ChatUiAction::Allow(p) => { let _ = store.add_conversation_allowed_path(&proj.id, &cid, p.clone())?; Ok(UiUpdate::ChatLine(format!("Allowed path for conversation: {}", p.display()))) }
        ChatUiAction::SwitchProjectConv { project_id, conv_id } => { let tp = store.load_project(&project_id)?; reload(&tp, &store.switch_conversation(&tp.id, &conv_id)?.id) }
        ChatUiAction::NewInProject { project_id } => { let tp = store.load_project(&project_id)?; reload(&tp, &store.create_conversation(&tp.id, None)?.id) }
    }
}
