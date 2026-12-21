use crate::{config::MochiConfig, session::SessionStore};
use async_trait::async_trait;
use std::{fs, io::{self, BufRead, Write}, path::{Component, Path, PathBuf}, sync::{Arc, RwLock, atomic::{AtomicBool, Ordering}}};

pub use crate::sandbox_procage::{
    AdapterChild, CagedRunOutput, detect_sandbox_backend, run_caged_command_with_net,
    run_pure_probe_binary, run_pure_probe_binary_sync, spawn_adapter_process,
};
#[cfg(any(test, feature = "test-support"))]
pub use crate::sandbox_procage::run_caged_command;
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub use crate::sandbox_procage::build_procage_policy_with_net;
#[cfg(all(any(target_os = "macos", target_os = "linux"), any(test, feature = "test-support")))]
pub use crate::sandbox_procage::build_procage_policy;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SandboxBackend { Procage, PolicyOnly }
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PermissionDecision { Deny, AllowOnce, AllowForConversation, AllowForProject }
#[derive(Debug, Clone)]
pub struct PermissionRequest { pub command: String, pub outside_paths: Vec<PathBuf>, pub reason: String }

#[async_trait]
pub trait PermissionApprover: Send + Sync { async fn approve(&self, req: &PermissionRequest) -> PermissionDecision; }
pub struct DenyAllApprover;
#[async_trait]
impl PermissionApprover for DenyAllApprover { async fn approve(&self, _: &PermissionRequest) -> PermissionDecision { PermissionDecision::Deny } }
#[cfg(any(test, feature = "test-support"))]
pub struct AllowAllApprover;
#[cfg(any(test, feature = "test-support"))]
#[async_trait]
impl PermissionApprover for AllowAllApprover { async fn approve(&self, _: &PermissionRequest) -> PermissionDecision { PermissionDecision::AllowOnce } }
pub struct TerminalApprover { pub store: Option<SessionStore>, pub project_id: Option<String>, pub conversation_id: Option<String> }

#[async_trait]
impl PermissionApprover for TerminalApprover {
    async fn approve(&self, req: &PermissionRequest) -> PermissionDecision {
        eprintln!("\n[Sandbox] Command requests expanded access:\n  Cmd: {}\n  Reason: {}", req.command, req.reason);
        for p in &req.outside_paths { eprintln!("  Path: {}", p.display()); }
        eprint!("Allow? [y] once / [c] conversation / [p] project / [N] deny: ");
        let _ = io::stderr().flush();
        let mut line = String::new();
        if io::stdin().lock().read_line(&mut line).is_err() { return PermissionDecision::Deny; }
        let dec = match line.trim().to_ascii_lowercase().as_str() {
            "y" | "once" => PermissionDecision::AllowOnce, "c" | "conv" | "conversation" => PermissionDecision::AllowForConversation,
            "p" | "proj" | "project" => PermissionDecision::AllowForProject, _ => PermissionDecision::Deny,
        };
        if let Some(store) = &self.store && let Some(pid) = &self.project_id {
            match dec {
                PermissionDecision::AllowForProject => for p in &req.outside_paths {
                    if let Err(e) = store.add_project_allowed_path(pid, p.clone()) {
                        eprintln!("[Sandbox] Warning: failed to persist project allowed path {}: {e:#}", p.display());
                    }
                },
                PermissionDecision::AllowForConversation => if let Some(cid) = &self.conversation_id {
                    for p in &req.outside_paths {
                        if let Err(e) = store.add_conversation_allowed_path(pid, cid, p.clone()) {
                            eprintln!("[Sandbox] Warning: failed to persist conversation allowed path {}: {e:#}", p.display());
                        }
                    }
                },
                _ => {}
            }
        }
        dec
    }
}

#[derive(Debug, Clone)]
pub struct SandboxPolicy {
    pub enabled: bool, pub project_id: Option<String>, pub project_root: PathBuf, pub project_data_dir: PathBuf, pub conv_dir: PathBuf,
    pub tool_outputs_dir: PathBuf, pub attachments_dir: PathBuf,
    pub project_scratchpad: PathBuf, pub conv_scratchpad: PathBuf, pub conv_assets: PathBuf,
    pub readonly_paths: Vec<PathBuf>, pub hidden_paths: Vec<PathBuf>,
    pub probes_public_only_dir: Option<PathBuf>,
    pub protected_probe_dirs: Vec<PathBuf>,
    pub protected_repo_root: Option<PathBuf>,
    pub extensions_dir: Option<PathBuf>, pub ephemeral_extensions_dir: Option<PathBuf>,
    pub extensions_writable: bool, pub workspace_readonly: bool,
    pub bridge: Option<(String, u16, String)>,
    pub(crate) extra_allowed: Arc<RwLock<Vec<PathBuf>>>, pub(crate) allow_network: Arc<AtomicBool>,
}

impl SandboxPolicy {
    pub fn from_config(cfg: &MochiConfig) -> Self {
        Self {
            enabled: cfg.sandbox_enabled,
            project_id: cfg.project_id.clone(),
            project_root: canonicalize_best_effort(&cfg.workspace_dir), project_data_dir: canonicalize_best_effort(&cfg.project_data_dir),
            conv_dir: canonicalize_best_effort(&cfg.conversation_dir),
            tool_outputs_dir: canonicalize_best_effort(&cfg.tool_outputs_dir()), attachments_dir: canonicalize_best_effort(&cfg.conversation_dir.join("attachments")),
            project_scratchpad: canonicalize_best_effort(&cfg.project_scratchpad_dir()),
            conv_scratchpad: canonicalize_best_effort(&cfg.conv_scratchpad_dir()), conv_assets: canonicalize_best_effort(&cfg.conv_assets_dir()),
            readonly_paths: Vec::new(), hidden_paths: Vec::new(), probes_public_only_dir: None,
            protected_probe_dirs: Vec::new(), protected_repo_root: None,
            extensions_dir: None, ephemeral_extensions_dir: None,
            extensions_writable: false, workspace_readonly: false, bridge: None,
            extra_allowed: Arc::new(RwLock::new(cfg.extra_allowed_paths.iter().map(|p| canonicalize_best_effort(p)).collect())),
            allow_network: Arc::new(AtomicBool::new(cfg.allow_network)),
        }
    }
    #[cfg(any(test, feature = "test-support"))]
    pub fn disabled(workspace: &Path) -> Self { let mut p = Self::from_config(&MochiConfig::for_workspace(workspace)); p.enabled = false; p }
    #[cfg(any(test, feature = "test-support"))]
    pub fn with_readonly_paths(mut self, paths: Vec<PathBuf>) -> Self { self.readonly_paths = paths.into_iter().map(|p| canonicalize_best_effort(&p)).collect(); self }
    pub fn with_extra_readonly_paths(mut self, paths: impl IntoIterator<Item = PathBuf>) -> Self {
        for p in paths { let c = canonicalize_best_effort(&p); if !self.readonly_paths.contains(&c) { self.readonly_paths.push(c); } }
        self
    }
    pub fn with_hidden_paths(mut self, paths: impl IntoIterator<Item = PathBuf>) -> Self {
        for p in paths { let c = canonicalize_best_effort(&p); if !self.hidden_paths.contains(&c) { self.hidden_paths.push(c); } }
        self
    }
    /// Grants read-only visibility on `probes/<slug>/probe.rs` + `public/` while hiding every `probes/<slug>/private/`.
    pub fn with_probes_public_only(mut self, probes_dir: PathBuf) -> Self {
        self.probes_public_only_dir = Some(canonicalize_best_effort(&probes_dir));
        self
    }
    /// Marks a Probe folder (or probes root) as strictly read-only even under `--no-sandbox` (never skipping `target/`).
    pub fn with_protected_probe_dir(mut self, dir: PathBuf) -> Self {
        let c = canonicalize_best_effort(&dir);
        if !self.protected_probe_dirs.contains(&c) { self.protected_probe_dirs.push(c); }
        self
    }
    /// Marks an original repository root read-only while running inside an isolated worktree under `--no-sandbox`.
    pub fn with_protected_repo_root(mut self, root: PathBuf) -> Self {
        self.protected_repo_root = Some(canonicalize_best_effort(&root));
        self
    }
    pub fn with_extensions_from_config(mut self, cfg: &MochiConfig, writable: bool) -> Self {
        let ext_dir = crate::ext_store::ensure_extensions_repo(&cfg.resolved_data_dir()).unwrap_or_else(|_| cfg.extensions_dir());
        let eph_dir = cfg.ephemeral_extensions_dir(); let _ = fs::create_dir_all(&eph_dir);
        self.extensions_dir = Some(canonicalize_best_effort(&ext_dir)); self.ephemeral_extensions_dir = Some(canonicalize_best_effort(&eph_dir)); self.extensions_writable = writable;
        self = self.with_extra_readonly_paths(crate::ext_store::enabled_shared_readonly_paths(&cfg.workspace_dir, &cfg.extensions_settings));
        if !writable { self = self.with_extra_readonly_paths([ext_dir, eph_dir]); }
        self
    }
    pub fn with_workspace_readonly(mut self, ro: bool) -> Self { self.workspace_readonly = ro; self }
    pub fn with_bridge(mut self, addr: String, port: u16, token: String) -> Self { self.bridge = Some((addr, port, token)); self }
    pub fn add_allowed_path(&self, path: PathBuf) { let c = canonicalize_best_effort(&path); if let Ok(mut g) = self.extra_allowed.write() && !g.contains(&c) { g.push(c); } }
    pub fn set_allow_network(&self, allowed: bool) { self.allow_network.store(allowed, Ordering::Release); }
    pub fn is_network_allowed(&self) -> bool { self.allow_network.load(Ordering::Acquire) }
    pub fn persist_project_allow_network(&self, allow: bool) -> anyhow::Result<bool> {
        let (Some(pid), Some(store)) = (
            self.project_id.as_deref(),
            SessionStore::from_project_data_dir(&self.project_data_dir),
        ) else {
            return Ok(false);
        };
        store.set_project_allow_network(pid, allow)?;
        Ok(true)
    }
    pub fn allowed_roots(&self, extra_once: &[PathBuf]) -> Vec<PathBuf> {
        let mut roots = vec![
            self.project_root.clone(), self.project_scratchpad.clone(), self.conv_scratchpad.clone(),
            self.conv_assets.clone(), canonicalize_best_effort(Path::new("/tmp")), PathBuf::from("/tmp"),
        ];
        if self.extensions_writable { roots.extend([&self.extensions_dir, &self.ephemeral_extensions_dir].into_iter().flatten().cloned()); }
        if let Ok(g) = self.extra_allowed.read() { roots.extend(g.iter().cloned()); }
        roots.extend(extra_once.iter().map(|p| canonicalize_best_effort(p)));
        roots
    }
    pub fn is_path_allowed(&self, p: &Path, extra_once: &[PathBuf]) -> bool { let c = canonicalize_best_effort(p); self.allowed_roots(extra_once).iter().any(|r| c.starts_with(r)) }
}

pub fn canonicalize_best_effort(path: &Path) -> PathBuf {
    if let Ok(c) = fs::canonicalize(path) { return c; }
    let (mut cur, mut tail) = (path.to_path_buf(), Vec::new());
    while !cur.exists() { let (Some(name), Some(parent)) = (cur.file_name(), cur.parent()) else { break; }; tail.push(name.to_os_string()); cur = parent.to_path_buf(); }
    let base = fs::canonicalize(&cur).unwrap_or_else(|_| if path.is_absolute() { PathBuf::new() } else { std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")) });
    let mut combined = if base.as_os_str().is_empty() { cur } else { base };
    for part in tail.into_iter().rev() { combined.push(part); }
    let mut clean = PathBuf::new();
    for comp in combined.components() { match comp { Component::CurDir => {} Component::ParentDir => { clean.pop(); } c => clean.push(c.as_os_str()) } }
    clean
}
