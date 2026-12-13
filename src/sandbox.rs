use crate::config::MochiConfig;
use crate::session::SessionStore;
use async_trait::async_trait;
use std::collections::HashSet;
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, RwLock};

pub use crate::sandbox_procage::{CagedRunOutput, detect_sandbox_backend, run_caged_command};
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub use crate::sandbox_procage::build_procage_policy;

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
    pub workspace_readonly: bool,
    pub scratchpad_only_writes: bool,
    pub(crate) extra_allowed: Arc<RwLock<Vec<PathBuf>>>,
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
            workspace_readonly: false,
            scratchpad_only_writes: false,
            extra_allowed: Arc::new(RwLock::new(extra)),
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

    pub fn add_allowed_path(&self, path: PathBuf) {
        let canon = canonicalize_best_effort(&path);
        if let Ok(mut guard) = self.extra_allowed.write() && !guard.contains(&canon) { guard.push(canon); }
    }

    pub fn allowed_roots(&self, extra_once: &[PathBuf]) -> Vec<PathBuf> {
        let mut roots = vec![
            self.project_root.clone(), self.project_data_dir.clone(), self.conv_dir.clone(),
            canonicalize_best_effort(Path::new("/tmp")), PathBuf::from("/tmp"),
        ];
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

/// Shell-aware word splitter preserving spaces inside `'...'`, `"..."`, and `\ ` escapes,
/// while splitting on unquoted whitespace and shell operators (`;`, `|`, `&`, `(`, `)`).
fn split_shell_tokens(line: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut chars = line.chars().peekable();
    let mut quote: Option<char> = None;

    while let Some(ch) = chars.next() {
        match quote {
            Some('\'') => if ch == '\'' { quote = None; } else { cur.push(ch); },
            Some(_) => {
                if ch == '"' {
                    quote = None;
                } else if ch == '\\' {
                    if let Some(&next) = chars.peek()
                        && matches!(next, '"' | '\\' | '$' | '`' | ' ')
                    {
                        cur.push(chars.next().unwrap());
                    } else {
                        cur.push(ch);
                    }
                } else {
                    cur.push(ch);
                }
            }
            None => match ch {
                '\'' | '"' => { quote = Some(ch); }
                '\\' => if let Some(next) = chars.next() { cur.push(next); },
                c if c.is_whitespace() || matches!(c, ';' | '|' | '&' | '(' | ')') => {
                    if !cur.is_empty() { tokens.push(std::mem::take(&mut cur)); }
                }
                _ => cur.push(ch),
            },
        }
    }
    if !cur.is_empty() { tokens.push(cur); }
    tokens
}

pub fn detect_outside_paths(command: &str, workspace: &Path, policy: &SandboxPolicy) -> Vec<PathBuf> {
    let sys_ro = ["/dev", "/usr", "/bin", "/sbin", "/opt/homebrew", "/System", "/Library", "/etc", "/private/etc", "/tmp", "/private/tmp", "/proc", "/sys"];
    let user_roots = ["/Users", "/home", "/Volumes", "/var", "/private/var", "/root", "/mnt", "/media"];
    let (mut out, mut seen, ws, mut heredoc_end) = (Vec::new(), HashSet::new(), canonicalize_best_effort(workspace), None::<String>);

    for raw_line in command.lines() {
        let line = raw_line.trim();
        if let Some(end) = &heredoc_end {
            if line == end { heredoc_end = None; }
            continue;
        }
        if let Some(idx) = line.find("<<") {
            let tag = line[idx + 2..].trim_start_matches('-').split_whitespace().next().unwrap_or("").trim_matches(|c| c == '\'' || c == '"');
            if !tag.is_empty() { heredoc_end = Some(tag.to_string()); }
        }
        let mut prev_redirect = false;
        for raw_tok in split_shell_tokens(line) {
            if matches!(raw_tok.as_str(), ">" | ">>" | "1>" | "1>>" | "2>" | "2>>" | "<") { prev_redirect = true; continue; }
            let mut tok = raw_tok.trim_matches(|c| matches!(c, '\'' | '"' | ';' | ')' | '(' | ','));
            let is_write = prev_redirect || tok.starts_with('>') || tok.starts_with(">>");
            prev_redirect = false;
            tok = tok.trim_start_matches('>').trim_start_matches('<');
            if let Some((_, rhs)) = tok.split_once('=') && tok.starts_with('-') { tok = rhs.trim_matches(|c| c == '\'' || c == '"'); }
            if tok.is_empty() || tok.contains("://") { continue; }
            let candidate = if tok == "~" || tok.starts_with("~/") {
                let Ok(home) = std::env::var("HOME") else { continue; };
                if tok == "~" { PathBuf::from(home) } else { PathBuf::from(home).join(&tok[2..]) }
            } else if tok.starts_with('/') {
                let p = PathBuf::from(tok);
                let in_sys = sys_ro.iter().any(|s| tok == *s || tok.starts_with(&format!("{s}/")));
                if in_sys && !(is_write && !tok.starts_with("/dev") && !tok.starts_with("/tmp") && !tok.starts_with("/private/tmp")) { continue; }
                let in_user = user_roots.iter().any(|r| tok.starts_with(&format!("{r}/")));
                if !in_user && !is_write && !p.exists() && !p.parent().is_some_and(Path::exists) { continue; }
                p
            } else if tok.contains("..") { ws.join(tok) } else { continue; };
            let canon = canonicalize_best_effort(&candidate);
            if !policy.is_path_allowed(&canon, &[]) && seen.insert(canon.clone()) { out.push(canon); }
        }
    }
    out
}
