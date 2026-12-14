use crate::config::MochiConfig;
use crate::session::SessionStore;
use async_trait::async_trait;
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, RwLock, atomic::{AtomicBool, Ordering}};

pub use crate::sandbox_procage::{
    CagedRunOutput, detect_sandbox_backend, run_caged_command, run_caged_command_with_net,
};
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub use crate::sandbox_procage::{build_procage_policy, build_procage_policy_with_net};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SandboxBackend { Procage, PolicyOnly }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PermissionDecision { Deny, AllowOnce, AllowForConversation, AllowForProject }

#[derive(Debug, Clone)]
pub struct PermissionRequest { pub command: String, pub outside_paths: Vec<PathBuf>, pub reason: String }

#[async_trait]
pub trait PermissionApprover: Send + Sync {
    async fn approve(&self, req: &PermissionRequest) -> PermissionDecision;
}

pub struct DenyAllApprover;
#[async_trait]
impl PermissionApprover for DenyAllApprover {
    async fn approve(&self, _req: &PermissionRequest) -> PermissionDecision { PermissionDecision::Deny }
}

pub struct AllowAllApprover;
#[async_trait]
impl PermissionApprover for AllowAllApprover {
    async fn approve(&self, _req: &PermissionRequest) -> PermissionDecision { PermissionDecision::AllowOnce }
}

pub struct TerminalApprover {
    pub store: Option<SessionStore>,
    pub project_id: Option<String>,
    pub conversation_id: Option<String>,
}

#[async_trait]
impl PermissionApprover for TerminalApprover {
    async fn approve(&self, req: &PermissionRequest) -> PermissionDecision {
        eprintln!("\n[Sandbox] Command requests access outside Project/Data/tmp:\n  Cmd: {}", req.command);
        for p in &req.outside_paths { eprintln!("  Path: {}", p.display()); }
        eprint!("Allow? [y] once / [c] conversation / [p] project / [N] deny: ");
        let _ = io::stderr().flush();
        let mut line = String::new();
        if io::stdin().lock().read_line(&mut line).is_err() { return PermissionDecision::Deny; }
        let dec = match line.trim().to_ascii_lowercase().as_str() {
            "y" | "once" => PermissionDecision::AllowOnce,
            "c" | "conv" | "conversation" => PermissionDecision::AllowForConversation,
            "p" | "proj" | "project" => PermissionDecision::AllowForProject,
            _ => PermissionDecision::Deny,
        };
        if let Some(store) = &self.store && let Some(pid) = &self.project_id {
            match dec {
                PermissionDecision::AllowForProject => { for p in &req.outside_paths { let _ = store.add_project_allowed_path(pid, p.clone()); } }
                PermissionDecision::AllowForConversation => if let Some(cid) = &self.conversation_id {
                    for p in &req.outside_paths { let _ = store.add_conversation_allowed_path(pid, cid, p.clone()); }
                },
                _ => {}
            }
        }
        dec
    }
}

#[derive(Debug, Clone)]
pub struct SandboxPolicy {
    pub enabled: bool,
    pub project_root: PathBuf,
    pub project_data_dir: PathBuf,
    pub conv_dir: PathBuf,
    pub project_scratchpad: PathBuf,
    pub conv_scratchpad: PathBuf,
    pub conv_assets: PathBuf,
    pub readonly_paths: Vec<PathBuf>,
    pub writable_files: Vec<PathBuf>,
    pub extensions_dir: Option<PathBuf>,
    pub ephemeral_extensions_dir: Option<PathBuf>,
    pub extensions_writable: bool,
    pub workspace_readonly: bool,
    pub scratchpad_only_writes: bool,
    pub bridge: Option<(String, u16, String)>,
    pub(crate) extra_allowed: Arc<RwLock<Vec<PathBuf>>>,
    pub(crate) allow_network: Arc<AtomicBool>,
}

impl SandboxPolicy {
    pub fn from_config(cfg: &MochiConfig) -> Self {
        let extra: Vec<PathBuf> = cfg.extra_allowed_paths.iter().map(|p| canonicalize_best_effort(p)).collect();
        Self {
            enabled: cfg.sandbox_enabled,
            project_root: canonicalize_best_effort(&cfg.workspace_dir),
            project_data_dir: canonicalize_best_effort(&cfg.project_data_dir),
            conv_dir: canonicalize_best_effort(&cfg.conversation_dir),
            project_scratchpad: canonicalize_best_effort(&cfg.project_scratchpad_dir()),
            conv_scratchpad: canonicalize_best_effort(&cfg.conv_scratchpad_dir()),
            conv_assets: canonicalize_best_effort(&cfg.conv_assets_dir()),
            readonly_paths: Vec::new(),
            writable_files: Vec::new(),
            extensions_dir: None,
            ephemeral_extensions_dir: None,
            extensions_writable: false,
            workspace_readonly: false,
            scratchpad_only_writes: false,
            bridge: None,
            extra_allowed: Arc::new(RwLock::new(extra)),
            allow_network: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn disabled(workspace: &Path) -> Self {
        let mut p = Self::from_config(&MochiConfig::for_workspace(workspace));
        p.enabled = false;
        p
    }

    pub fn with_readonly_paths(mut self, paths: Vec<PathBuf>) -> Self {
        self.readonly_paths = paths.into_iter().map(|p| canonicalize_best_effort(&p)).collect();
        self
    }

    pub fn with_extra_readonly_paths(mut self, paths: impl IntoIterator<Item = PathBuf>) -> Self {
        for p in paths {
            let c = canonicalize_best_effort(&p);
            if !self.readonly_paths.contains(&c) {
                self.readonly_paths.push(c);
            }
        }
        self
    }

    pub fn with_extensions_rw(mut self, ext_dir: PathBuf, eph_dir: PathBuf) -> Self {
        self.extensions_dir = Some(canonicalize_best_effort(&ext_dir));
        self.ephemeral_extensions_dir = Some(canonicalize_best_effort(&eph_dir));
        self.extensions_writable = true;
        self
    }

    pub fn with_extensions_from_config(mut self, cfg: &MochiConfig, writable: bool) -> Self {
        let data_dir = cfg.resolved_data_dir();
        let cfg_dir = crate::config::UserSettings::config_dir();
        let ext_dir = crate::ext_store::ensure_extensions_repo(&data_dir, Some(&cfg_dir))
            .unwrap_or_else(|_| cfg.extensions_dir());
        let eph_dir = cfg.ephemeral_extensions_dir();
        let _ = fs::create_dir_all(&eph_dir);
        self.extensions_dir = Some(canonicalize_best_effort(&ext_dir));
        self.ephemeral_extensions_dir = Some(canonicalize_best_effort(&eph_dir));
        self.extensions_writable = writable;
        let shared_ro = crate::ext_store::enabled_shared_readonly_paths(&cfg.workspace_dir, &cfg.extensions_settings);
        self = self.with_extra_readonly_paths(shared_ro);
        if !writable {
            self = self.with_extra_readonly_paths([ext_dir, eph_dir]);
        }
        self
    }

    pub fn with_workspace_readonly(mut self, ro: bool) -> Self {
        self.workspace_readonly = ro;
        self
    }

    pub fn with_scratchpad_only_writes(mut self, scratchpad_only: bool) -> Self {
        self.scratchpad_only_writes = scratchpad_only;
        self
    }

    pub fn with_writable_files(mut self, files: Vec<PathBuf>) -> Self {
        self.writable_files = files.into_iter().map(|p| canonicalize_best_effort(&p)).collect();
        self
    }

    pub fn with_bridge(mut self, addr: String, port: u16, token: String) -> Self {
        self.bridge = Some((addr, port, token));
        self
    }

    pub fn add_allowed_path(&self, path: PathBuf) {
        let canon = canonicalize_best_effort(&path);
        if let Ok(mut guard) = self.extra_allowed.write() && !guard.contains(&canon) { guard.push(canon); }
    }

    pub fn set_allow_network(&self, allowed: bool) {
        self.allow_network.store(allowed, Ordering::Release);
    }

    pub fn is_network_allowed(&self) -> bool {
        self.allow_network.load(Ordering::Acquire)
    }

    pub fn allowed_roots(&self, extra_once: &[PathBuf]) -> Vec<PathBuf> {
        let mut roots = vec![
            self.project_root.clone(), self.project_data_dir.clone(), self.conv_dir.clone(),
            canonicalize_best_effort(Path::new("/tmp")), PathBuf::from("/tmp"),
        ];
        if self.extensions_writable {
            if let Some(d) = &self.extensions_dir { roots.push(d.clone()); }
            if let Some(d) = &self.ephemeral_extensions_dir { roots.push(d.clone()); }
        }
        if let Ok(guard) = self.extra_allowed.read() { roots.extend(guard.iter().cloned()); }
        roots.extend(extra_once.iter().map(|p| canonicalize_best_effort(p)));
        roots
    }

    pub fn is_path_allowed(&self, p: &Path, extra_once: &[PathBuf]) -> bool {
        let canon = canonicalize_best_effort(p);
        self.allowed_roots(extra_once).iter().any(|r| canon.starts_with(r))
    }
}

pub fn canonicalize_best_effort(path: &Path) -> PathBuf {
    if let Ok(c) = fs::canonicalize(path) { return c; }
    let mut cur = path.to_path_buf();
    let mut tail = Vec::new();
    while !cur.exists() {
        let Some(name) = cur.file_name() else { break; };
        tail.push(name.to_os_string());
        let Some(parent) = cur.parent() else { break; };
        cur = parent.to_path_buf();
    }
    let base = fs::canonicalize(&cur).unwrap_or_else(|_| {
        if path.is_absolute() { PathBuf::new() } else { std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")) }
    });
    let mut combined = if base.as_os_str().is_empty() { cur } else { base };
    for part in tail.into_iter().rev() { combined.push(part); }
    let mut clean = PathBuf::new();
    for comp in combined.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => { clean.pop(); }
            c => clean.push(c.as_os_str()),
        }
    }
    clean
}
