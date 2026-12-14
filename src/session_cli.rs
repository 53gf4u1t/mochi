use crate::archive::is_conversation_archived;
use crate::banner::CliFmt;
use crate::config::{MochiConfig, UserSettings};
use crate::ledger::LivingLedger;
use crate::session::{ConversationMeta, ProjectMeta, SessionStore};
use crate::tui_modals::hydrate_companion_session_with_meta;
use crate::tui_state::{ChatUiAction, UiUpdate};
use anyhow::{Context, Result};
use clap::Subcommand;
use std::path::{Path, PathBuf};

#[derive(Subcommand)]
pub enum ChatCommands {
    /// List conversations in this project (active conversation marked *)
    List,
    /// Create a new isolated conversation and set it active
    New { #[arg(long)] title: Option<String> },
    /// Switch active conversation by ID, unique ID prefix, or title
    #[command(visible_alias = "use")]
    Switch { query: String },
    /// Rename a conversation by ID, unique ID prefix, or title
    Rename { query: String, title: String },
    /// Delete a conversation and all of its sub-conversations, assets, probes, and scratchpads
    #[command(visible_alias = "rm")]
    Delete { query: String },
    /// Show conversation details, paths, and registered sub-conversations
    Show { query: Option<String> },
    /// Copy an input image or asset file into the conversation's assets/ folder
    Attach { file: PathBuf, #[arg(long)] conv: Option<String> },
    /// Grant an outside filesystem path to this conversation or project sandbox
    Allow {
        path: PathBuf,
        #[arg(long)]
        project: bool,
        #[arg(long)]
        conv: Option<String>,
    },
}

#[derive(Subcommand)]
pub enum ProjectCommands {
    /// List known projects in Mochi's app data store
    List,
    /// Show the current workspace's project metadata and paths
    Show,
    /// Rename the current workspace's project display name
    Rename { name: String },
    /// Delete a project entry and its conversations from Mochi app data (never deletes source code)
    Delete { project_id: String },
}

pub fn resolve_session_for_run(
    store: &SessionStore,
    workspace: &Path,
    new_conv: bool,
    resume: Option<&str>,
) -> Result<(ProjectMeta, ConversationMeta)> {
    let _ = crate::worktree::ensure_workspace_git_repo(workspace);
    let proj = store.ensure_project(workspace)?;
    let conv = if new_conv {
        store.create_conversation(&proj.id, None)?
    } else if let Some(q) = resume {
        store.switch_conversation(&proj.id, q)?
    } else {
        store.get_or_create_active_conversation(&proj.id)?
    };
    let proj = store.load_project(&proj.id)?;
    Ok((proj, conv))
}

pub fn run_chat_cmd(store: &SessionStore, workspace: &Path, action: ChatCommands) -> Result<()> {
    let f = CliFmt::auto();
    let proj = store.ensure_project(workspace)?;
    match action {
        ChatCommands::List => {
            let convs = store.list_conversations(&proj.id)?;
            f.heading(&format!("Conversations · {}", proj.name));
            if convs.is_empty() { f.info("No conversations yet — run `mochi chat new` or launch `mochi`."); }
            for c in convs {
                let active = proj.active_conversation_id.as_deref() == Some(&c.id);
                let mark = if active { format!("{}●{}", f.green, f.reset) } else { format!("{}○{}", f.dim, f.reset) };
                let arch = if is_conversation_archived(store, &proj.id, &c.id) { format!(" {}[archived]{}", f.dim, f.reset) } else { String::new() };
                println!("  {mark} {:<16} {}{}{} {}({} sub){}{arch}", c.id, f.bold, c.title, f.reset, f.dim, c.subconversations.len(), f.reset);
            }
            println!();
        }
        ChatCommands::New { title } => {
            let c = store.create_conversation(&proj.id, title.as_deref())?;
            f.ok(format!("Created conversation {} ({})", c.id, c.title));
        }
        ChatCommands::Switch { query } => {
            let c = store.switch_conversation(&proj.id, &query)?;
            f.ok(format!("Switched to {} ({})", c.id, c.title));
        }
        ChatCommands::Rename { query, title } => {
            let c = store.rename_conversation(&proj.id, &query, &title)?;
            f.ok(format!("Renamed {} → {}", c.id, c.title));
        }
        ChatCommands::Delete { query } => {
            let c = store.delete_conversation(&proj.id, &query)?;
            let updated = store.load_project(&proj.id)?;
            f.ok(format!("Deleted {} ({}) · active: {}", c.id, c.title, updated.active_conversation_id.as_deref().unwrap_or("none")));
        }
        ChatCommands::Show { query } => {
            let conv = match query {
                Some(q) => store.resolve_conversation(&proj.id, &q)?,
                None => store.get_or_create_active_conversation(&proj.id)?,
            };
            f.heading(&format!("{} ({})", conv.title, conv.id));
            f.kv("Project", format!("{} ({})", proj.name, proj.id));
            f.kv("Directory", store.conversation_dir(&proj.id, &conv.id).display());
            f.kv("Scratchpad", store.conv_scratchpad_dir(&proj.id, &conv.id).display());
            f.kv("Assets", store.conv_assets_dir(&proj.id, &conv.id).display());
            for p in &conv.allowed_paths { f.kv("Allowed", p.display()); }
            for s in &conv.subconversations { f.kv(&s.kind, format!("{} ({})", s.id, s.rel_path)); }
            println!();
        }
        ChatCommands::Attach { file, conv } => {
            let target = match conv {
                Some(q) => store.resolve_conversation(&proj.id, &q)?,
                None => store.get_or_create_active_conversation(&proj.id)?,
            };
            let dst = store.attach_asset(&proj.id, &target.id, &file)?;
            f.ok(format!("Attached {} → {}", file.display(), dst.display()));
        }
        ChatCommands::Allow { path, project, conv } => {
            if project {
                let p = store.add_project_allowed_path(&proj.id, path.clone())?;
                f.ok(format!("Allowed {} for project {} ({} total)", path.display(), p.id, p.allowed_paths.len()));
            } else {
                let target = match conv {
                    Some(q) => store.resolve_conversation(&proj.id, &q)?,
                    None => store.get_or_create_active_conversation(&proj.id)?,
                };
                let c = store.add_conversation_allowed_path(&proj.id, &target.id, path.clone())?;
                f.ok(format!("Allowed {} for conversation {} ({} total)", path.display(), c.id, c.allowed_paths.len()));
            }
        }
    }
    Ok(())
}

pub fn run_project_cmd(store: &SessionStore, workspace: &Path, action: ProjectCommands) -> Result<()> {
    let f = CliFmt::auto();
    match action {
        ProjectCommands::List => {
            let list = store.list_projects()?;
            f.heading("Projects");
            if list.is_empty() { f.info("No projects stored yet."); }
            for p in list {
                println!("  {}{:<16}{} {:<18} {}{}{}", f.bold, p.name, f.reset, p.id, f.dim, p.root_path.display(), f.reset);
            }
            println!();
        }
        ProjectCommands::Show => {
            let p = store.ensure_project(workspace)?;
            let convs = store.list_conversations(&p.id)?;
            f.heading(&format!("{} ({})", p.name, p.id));
            f.kv("Root", p.root_path.display());
            f.kv("Data", store.project_dir(&p.id).display());
            f.kv("Scratchpad", store.project_scratchpad_dir(&p.id).display());
            f.kv("Conversations", convs.len());
            f.kv("Active", p.active_conversation_id.as_deref().unwrap_or("none"));
            for a in &p.allowed_paths { f.kv("Allowed", a.display()); }
            println!();
        }
        ProjectCommands::Rename { name } => {
            let p = store.ensure_project(workspace)?;
            let u = store.rename_project(&p.id, &name)?;
            f.ok(format!("Renamed project {} → {}", u.id, u.name));
        }
        ProjectCommands::Delete { project_id } => {
            store.delete_project(&project_id).context("delete project data")?;
            f.ok(format!("Deleted project data for '{project_id}' (source files untouched)"));
        }
    }
    Ok(())
}

pub fn handle_tui_chat_action(act: ChatUiAction, config: &MochiConfig, settings: &UserSettings) -> Result<UiUpdate> {
    let store = SessionStore::from_project_data_dir(&config.project_data_dir).unwrap_or_else(SessionStore::default_global);
    let proj = store.ensure_project(&config.workspace_dir)?;
    let cid = config.conversation_id.clone().unwrap_or_else(|| "default".into());
    match act {
        ChatUiAction::List => {
            let lines = store.list_conversations(&proj.id)?.into_iter().map(|c| {
                let m = if proj.active_conversation_id.as_deref() == Some(&c.id) { "*" } else { " " };
                let arch = if is_conversation_archived(&store, &proj.id, &c.id) { " [archived]" } else { "" };
                format!(" {m} {} | {} (sub={}){arch}", c.id, c.title, c.subconversations.len())
            }).collect::<Vec<_>>().join("\n");
            Ok(UiUpdate::ChatLine(format!("Conversations:\n{lines}")))
        }
        ChatUiAction::New(title) => reload_conv(&store, config, settings, store.create_conversation(&proj.id, title.as_deref())?.id),
        ChatUiAction::Switch(q) => reload_conv(&store, config, settings, store.switch_conversation(&proj.id, &q)?.id),
        ChatUiAction::Rename(t) => { let c = store.rename_conversation(&proj.id, &cid, &t)?; Ok(UiUpdate::ChatLine(format!("Renamed active conversation -> {}", c.title))) }
        ChatUiAction::Delete(q) => {
            let _ = store.delete_conversation(&proj.id, &q)?;
            let next = store.get_or_create_active_conversation(&proj.id)?;
            reload_conv(&store, config, settings, next.id)
        }
        ChatUiAction::Attach(p) => { let d = store.attach_asset(&proj.id, &cid, &p)?; Ok(UiUpdate::ChatLine(format!("Attached -> {}", d.display()))) }
        ChatUiAction::Allow(p) => { let _ = store.add_conversation_allowed_path(&proj.id, &cid, p.clone())?; Ok(UiUpdate::ChatLine(format!("Allowed path for conversation: {}", p.display()))) }
        ChatUiAction::SwitchProjectConv { project_id, conv_id } => {
            let target_proj = store.load_project(&project_id)?;
            let conv = store.switch_conversation(&target_proj.id, &conv_id)?;
            reload_project_conv(&store, &target_proj, &conv.id, settings)
        }
        ChatUiAction::NewInProject { project_id } => {
            let target_proj = store.load_project(&project_id)?;
            let conv = store.create_conversation(&target_proj.id, None)?;
            reload_project_conv(&store, &target_proj, &conv.id, settings)
        }
    }
}

fn reload_conv(store: &SessionStore, base: &MochiConfig, settings: &UserSettings, cid: String) -> Result<UiUpdate> {
    let proj = store.ensure_project(&base.workspace_dir)?;
    reload_project_conv(store, &proj, &cid, settings)
}

fn reload_project_conv(store: &SessionStore, proj: &crate::session::ProjectMeta, cid: &str, settings: &UserSettings) -> Result<UiUpdate> {
    let conv = store.load_conversation(&proj.id, cid)?;
    let next_cfg = MochiConfig::for_workspace(&proj.root_path).with_settings(settings).with_global_user_store().with_conversation(store, proj, &conv);
    let ledger = LivingLedger::load(next_cfg.ledger_path()).unwrap_or_default();
    let (chat_lines, chat_timestamps, pending_question) = hydrate_companion_session_with_meta(&next_cfg, settings);
    Ok(UiUpdate::ConversationLoaded { config: Box::new(next_cfg), chat_lines, chat_timestamps, pending_question, ledger })
}
