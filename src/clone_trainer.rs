use crate::setup::clone_runtime_dir;
use anyhow::Result;
use parking_lot::Mutex;
#[cfg(unix)]
use process_wrap::tokio::ProcessGroup;
use process_wrap::tokio::{CommandWrap, KillOnDrop};
use serde::{Deserialize, Serialize};
use std::{fs, path::{Path, PathBuf}, process::Stdio, sync::Arc, time::Duration};
use tokio::{io::{AsyncBufReadExt, AsyncReadExt, BufReader}, sync::{mpsc, oneshot}};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CloneTunePreset { #[default] Feather, Balanced, Fast, Custom }
impl CloneTunePreset {
    pub fn label(self) -> &'static str { match self { Self::Feather => "feather", Self::Balanced => "balanced", Self::Fast => "fast", Self::Custom => "custom" } }
    pub fn description(self) -> &'static str {
        match self {
            Self::Feather => "Feather (8–16 GB RAM · Base M-series or 6–8 GB GPU — cool & quiet, ~256 MB VRAM)",
            Self::Balanced => "Balanced (24–32 GB RAM · M-series Pro or 12 GB GPU — faster learning, ~512 MB VRAM)",
            Self::Fast => "Fast (36 GB+ RAM · M-series Max/Ultra or 16 GB+ GPU — full speed, ~1.5 GB VRAM)",
            Self::Custom => "Custom (Manual rank, sequence length, cooldown & memory cap)",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CloneTuneConfig {
    #[serde(default)] pub preset: CloneTunePreset, #[serde(default)] pub paused: bool, #[serde(default = "d_rank")] pub rank: u16,
    #[serde(default = "d_seq")] pub max_seq_length: u16, #[serde(default = "d_bs")] pub batch_size: u8, #[serde(default = "d_ga")] pub grad_accum: u8,
    #[serde(default = "d_steps")] pub steps_per_cycle: u16, #[serde(default = "d_cool")] pub step_cooldown_ms: u32,
    #[serde(default = "d_poll")] pub poll_sec: u16, #[serde(default = "d_cache")] pub mlx_cache_mb: u32, #[serde(default = "d_ckpt")] pub grad_checkpoint: bool,
}
fn d_rank() -> u16 { 4 } fn d_seq() -> u16 { 384 } fn d_bs() -> u8 { 1 } fn d_ga() -> u8 { 1 } fn d_steps() -> u16 { 4 } fn d_cool() -> u32 { 800 } fn d_poll() -> u16 { 15 } fn d_cache() -> u32 { 256 } fn d_ckpt() -> bool { true }
impl Default for CloneTuneConfig { fn default() -> Self { Self::for_preset(CloneTunePreset::Feather) } }
impl CloneTuneConfig {
    pub fn for_preset(preset: CloneTunePreset) -> Self {
        let (rank, max_seq_length, batch_size, grad_accum, steps_per_cycle, step_cooldown_ms, poll_sec, mlx_cache_mb, grad_checkpoint) = match preset {
            CloneTunePreset::Feather | CloneTunePreset::Custom => (4, 384, 1, 1, 4, 800, 15, 256, true),
            CloneTunePreset::Balanced => (8, 512, 1, 2, 12, 200, 8, 512, true),
            CloneTunePreset::Fast => (16, 1024, 2, 4, 32, 0, 3, 1536, false),
        };
        Self { preset, paused: false, rank, max_seq_length, batch_size, grad_accum, steps_per_cycle, step_cooldown_ms, poll_sec, mlx_cache_mb, grad_checkpoint }
    }
    pub fn apply_preset(&mut self, preset: CloneTunePreset) { let p = self.paused; if preset == CloneTunePreset::Custom { self.preset = preset; } else { *self = Self::for_preset(preset); self.paused = p; } }
    pub fn live_config_path(data_dir: &Path) -> PathBuf { data_dir.join("clone_tune.json") }
    pub fn adapter_output_dir(data_dir: &Path) -> PathBuf { clone_runtime_dir(data_dir).join("adapter") }
    pub fn save_live_config(&self, path: &Path) -> Result<()> { crate::fs_util::atomic_write(path, serde_json::to_string_pretty(self)?) }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TrainerTelemetry {
    #[serde(default)] pub state: String, #[serde(default)] pub preset: String, #[serde(default)] pub step: usize, #[serde(default)] pub total_steps: usize, #[serde(default)] pub total_trained_steps: usize,
    #[serde(default)] pub loss: Option<f32>, #[serde(default)] pub ema_loss: Option<f32>, #[serde(default)] pub steps_per_sec: Option<f32>, #[serde(default)] pub mem_mb: Option<u32>, #[serde(default)] pub examples: usize, #[serde(default)] pub message: String,
}
fn status_telem(state: &str, preset: &str, msg: impl Into<String>) -> TrainerTelemetry { TrainerTelemetry { state: state.into(), preset: preset.into(), message: msg.into(), ..Default::default() } }

#[derive(Debug, Clone)]
pub struct CloneTuneMetrics {
    pub state: String, pub preset: String, pub step: usize, pub total_steps: usize, pub total_trained_steps: usize, pub raw_progress: f32,
    pub smooth_progress: f32, pub ema_loss: Option<f32>, pub ema_steps_per_sec: Option<f32>, pub mem_mb: Option<u32>, pub examples: usize, pub message: String,
}
fn ema(prev: Option<f32>, next: f32) -> f32 { prev.map_or(next, |p| 0.25 * next + 0.75 * p) }
impl CloneTuneMetrics {
    pub fn new(cfg: &CloneTuneConfig) -> Self {
        Self { state: (if cfg.paused { "paused" } else { "waiting_data" }).into(), preset: cfg.preset.label().into(), step: 0, total_steps: cfg.steps_per_cycle as usize, total_trained_steps: 0, raw_progress: 0.0, smooth_progress: 0.0, ema_loss: None, ema_steps_per_sec: None, mem_mb: None, examples: 0, message: (if cfg.paused { "Paused" } else { "Watching for Q&A data" }).into() }
    }
    pub fn ingest(&mut self, ev: &TrainerTelemetry) {
        if !ev.state.is_empty() { self.state = ev.state.clone(); }
        if !ev.preset.is_empty() { self.preset = ev.preset.clone(); }
        self.step = ev.step; self.examples = ev.examples; self.total_trained_steps = ev.total_trained_steps.max(self.total_trained_steps);
        if ev.total_steps > 0 { self.total_steps = ev.total_steps; }
        if let Some(m) = ev.mem_mb { self.mem_mb = Some(m); }
        if !ev.message.is_empty() { self.message = ev.message.clone(); }
        if let Some(l) = ev.ema_loss.or(ev.loss) { self.ema_loss = Some(ema(self.ema_loss, l)); }
        if let Some(sps) = ev.steps_per_sec && sps > 0.0 { self.ema_steps_per_sec = Some(ema(self.ema_steps_per_sec, sps)); }
        self.raw_progress = match self.state.as_str() { "saved" | "idle" if self.examples > 0 => 1.0, "training" if self.total_steps > 0 => (self.step as f32 / self.total_steps as f32).clamp(0.05, 1.0), "waiting_data" => 0.0, _ => self.raw_progress };
        self.smooth_progress = if self.state == "training" && self.step == 0 { 0.05 } else { 0.25 * self.raw_progress + 0.75 * self.smooth_progress };
    }
    pub fn tick_smooth(&mut self) { let d = self.raw_progress - self.smooth_progress; self.smooth_progress = if d.abs() < 0.005 { self.raw_progress } else { (self.smooth_progress + d * 0.18).clamp(0.0, 1.0) }; }
}

pub struct TrainerLock(fs::File);
impl Drop for TrainerLock { fn drop(&mut self) { let _ = self.0.unlock(); } }
pub fn try_acquire_trainer_lock(data_dir: &Path) -> Option<TrainerLock> {
    let run_dir = data_dir.join("run"); let _ = fs::create_dir_all(&run_dir);
    let file = fs::OpenOptions::new().create(true).read(true).write(true).truncate(false).open(run_dir.join("clone_trainer.lock")).ok()?;
    file.try_lock().ok().map(|()| TrainerLock(file))
}

pub fn spawn_continuous_clone_trainer(data_dir: PathBuf, dataset_path: PathBuf, clone_model: String, tune_cfg: CloneTuneConfig, tx: mpsc::UnboundedSender<TrainerTelemetry>) -> oneshot::Sender<()> {
    let (stop_tx, mut stop_rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        let (live_cfg_path, telem_path, preset_s) = (CloneTuneConfig::live_config_path(&data_dir), data_dir.join("run").join("clone_trainer.telemetry.json"), tune_cfg.preset.label());
        let _ = tune_cfg.save_live_config(&live_cfg_path);
        let Some(_lock_file) = try_acquire_trainer_lock(&data_dir) else {
            let _ = tx.send(status_telem("shared", preset_s, "Shared trainer active in another Mochi window"));
            let mut iv = tokio::time::interval(Duration::from_secs(2));
            loop { tokio::select! { _ = &mut stop_rx => break, _ = iv.tick() => if let Ok(raw) = fs::read_to_string(&telem_path) && let Ok(ev) = serde_json::from_str::<TrainerTelemetry>(&raw) { let _ = tx.send(ev); } } }
            return;
        };
        let _ = crate::setup::ensure_clone_runtime_dir(&data_dir);
        let (clone_dir, out_dir) = (clone_runtime_dir(&data_dir), CloneTuneConfig::adapter_output_dir(&data_dir));
        let script = clone_dir.join("train_clone.py");
        if !script.exists() { let _ = tx.send(status_telem("unavailable", preset_s, "Clone runtime not synced; run setup")); return; }
        let (use_tp, cd_s, sc_s, ds_s, out_s, cfg_s) = (cfg!(target_os = "macos") && which::which("taskpolicy").is_ok(), clone_dir.display().to_string(), script.display().to_string(), dataset_path.display().to_string(), out_dir.display().to_string(), live_cfg_path.display().to_string());
        let mut wrap = CommandWrap::with_new(if use_tp { "taskpolicy" } else { "uv" }, |cmd| {
            if use_tp { cmd.args(["-b", "uv"]); }
            cmd.args(["run", "--project", &cd_s, "python", &sc_s, "--dataset", &ds_s, "--model", &clone_model, "--output-dir", &out_s, "--preset", preset_s, "--config-file", &cfg_s, "--continuous"]).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
        });
        #[cfg(unix)]
        wrap.wrap(ProcessGroup::leader());
        wrap.wrap(KillOnDrop);
        let Ok(mut child) = wrap.spawn() else { let _ = tx.send(status_telem("unavailable", preset_s, "Could not launch uv clone trainer")); return; };
        let Some(stdout) = child.stdout().take() else { return; };
        let stderr_tail = Arc::new(Mutex::new(String::new()));
        let stderr_task = child.stderr().take().map(|mut stderr| {
            let buf = Arc::clone(&stderr_tail);
            tokio::spawn(async move {
                let mut chunk = [0u8; 1024];
                while let Ok(n) = stderr.read(&mut chunk).await {
                    if n == 0 { break; }
                    let mut g = buf.lock(); g.push_str(&String::from_utf8_lossy(&chunk[..n]));
                    if g.len() > 4096 { let mut cut = g.len() - 4096; while cut < g.len() && !g.is_char_boundary(cut) { cut += 1; } g.drain(..cut); }
                }
            })
        });
        let (mut lines, mut stopped_by_caller) = (BufReader::new(stdout).lines(), false);
        loop {
            tokio::select! {
                _ = &mut stop_rx => { stopped_by_caller = true; let _ = Box::into_pin(child.kill()).await; break; }
                line = lines.next_line() => match line {
                    Ok(Some(raw)) => if let Ok(ev) = serde_json::from_str::<TrainerTelemetry>(raw.trim()) {
                        let _ = crate::fs_util::atomic_write(&telem_path, raw.trim());
                        if matches!(ev.state.as_str(), "training" | "completed" | "error" | "paused") { crate::system_log::emit(None, None, crate::system_log::SystemEventKind::CloneEvent { action: ev.state.clone(), samples: ev.examples, duration_ms: 0, detail: ev.message.clone() }); }
                        let _ = tx.send(ev);
                    },
                    _ => break,
                }
            }
        }
        let _ = child.wait().await;
        if let Some(t) = stderr_task { let _ = tokio::time::timeout(Duration::from_millis(100), t).await; }
        if !stopped_by_caller {
            let err = stderr_tail.lock().trim().to_string();
            if !err.is_empty() {
                let mut tail: Vec<&str> = err.lines().rev().take(3).collect(); tail.reverse();
                let _ = tx.send(status_telem("error", preset_s, format!("Trainer exited: {}", tail.join(" | ").chars().take(240).collect::<String>())));
            }
        }
    }); stop_tx
}
