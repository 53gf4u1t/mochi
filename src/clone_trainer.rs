use crate::setup::clone_runtime_dir;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;
use tokio::sync::{mpsc, oneshot};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CloneTunePreset {
    #[default]
    Feather,
    Balanced,
    Fast,
    Custom,
}

impl CloneTunePreset {
    pub fn label(self) -> &'static str {
        match self { Self::Feather => "feather", Self::Balanced => "balanced", Self::Fast => "fast", Self::Custom => "custom" }
    }
    pub fn description(self) -> &'static str {
        match self {
            Self::Feather => "Feather (bare min: r=4 q/v, seq=384, bs=1, 800ms cooldown, 256MB cap)",
            Self::Balanced => "Balanced (r=8 q/k/v/o, seq=512, bs=1, 200ms cooldown, 512MB cap)",
            Self::Fast => "Fast (strong Mac: r=16 all-proj, seq=1024, bs=2, 0ms cooldown, 1.5GB cap)",
            Self::Custom => "Custom (user-configured rank, seq, batch, steps, cooldown, cache cap)",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CloneTuneConfig {
    #[serde(default)] pub preset: CloneTunePreset,
    #[serde(default)] pub paused: bool,
    #[serde(default = "d_rank")] pub rank: u16,
    #[serde(default = "d_seq")] pub max_seq_length: u16,
    #[serde(default = "d_bs")] pub batch_size: u8,
    #[serde(default = "d_ga")] pub grad_accum: u8,
    #[serde(default = "d_steps")] pub steps_per_cycle: u16,
    #[serde(default = "d_cool")] pub step_cooldown_ms: u32,
    #[serde(default = "d_poll")] pub poll_sec: u16,
    #[serde(default = "d_cache")] pub mlx_cache_mb: u32,
    #[serde(default = "d_ckpt")] pub grad_checkpoint: bool,
}

fn d_rank() -> u16 { 4 } fn d_seq() -> u16 { 384 } fn d_bs() -> u8 { 1 } fn d_ga() -> u8 { 1 }
fn d_steps() -> u16 { 4 } fn d_cool() -> u32 { 800 } fn d_poll() -> u16 { 15 } fn d_cache() -> u32 { 256 }
fn d_ckpt() -> bool { true }

impl Default for CloneTuneConfig {
    fn default() -> Self { Self::for_preset(CloneTunePreset::Feather) }
}

impl CloneTuneConfig {
    pub fn for_preset(preset: CloneTunePreset) -> Self {
        match preset {
            CloneTunePreset::Feather => Self {
                preset, paused: false, rank: 4, max_seq_length: 384, batch_size: 1, grad_accum: 1,
                steps_per_cycle: 4, step_cooldown_ms: 800, poll_sec: 15, mlx_cache_mb: 256, grad_checkpoint: true,
            },
            CloneTunePreset::Balanced => Self {
                preset, paused: false, rank: 8, max_seq_length: 512, batch_size: 1, grad_accum: 2,
                steps_per_cycle: 12, step_cooldown_ms: 200, poll_sec: 8, mlx_cache_mb: 512, grad_checkpoint: true,
            },
            CloneTunePreset::Fast => Self {
                preset, paused: false, rank: 16, max_seq_length: 1024, batch_size: 2, grad_accum: 4,
                steps_per_cycle: 32, step_cooldown_ms: 0, poll_sec: 3, mlx_cache_mb: 1536, grad_checkpoint: false,
            },
            CloneTunePreset::Custom => Self { preset, ..Self::for_preset(CloneTunePreset::Feather) },
        }
    }

    pub fn apply_preset(&mut self, preset: CloneTunePreset) {
        let paused = self.paused;
        if preset == CloneTunePreset::Custom { self.preset = CloneTunePreset::Custom; }
        else { *self = Self::for_preset(preset); self.paused = paused; }
    }

    pub fn live_config_path(data_dir: &Path) -> PathBuf { data_dir.join("clone_tune.json") }
    pub fn adapter_output_dir(data_dir: &Path) -> PathBuf { clone_runtime_dir(data_dir).join("adapter") }

    pub fn save_live_config(&self, path: &Path) -> Result<()> {
        if let Some(p) = path.parent() { fs::create_dir_all(p)?; }
        let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
        fs::write(&tmp, serde_json::to_string_pretty(self)?)?;
        fs::rename(&tmp, path)?;
        Ok(())
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TrainerTelemetry {
    #[serde(default)] pub state: String,
    #[serde(default)] pub preset: String,
    #[serde(default)] pub step: usize,
    #[serde(default)] pub total_steps: usize,
    #[serde(default)] pub total_trained_steps: usize,
    #[serde(default)] pub loss: Option<f32>,
    #[serde(default)] pub ema_loss: Option<f32>,
    #[serde(default)] pub steps_per_sec: Option<f32>,
    #[serde(default)] pub mem_mb: Option<u32>,
    #[serde(default)] pub examples: usize,
    #[serde(default)] pub message: String,
}

#[derive(Debug, Clone)]
pub struct CloneTuneMetrics {
    pub state: String,
    pub preset: String,
    pub step: usize,
    pub total_steps: usize,
    pub total_trained_steps: usize,
    pub raw_progress: f32,
    pub smooth_progress: f32,
    pub ema_loss: Option<f32>,
    pub ema_steps_per_sec: Option<f32>,
    pub mem_mb: Option<u32>,
    pub examples: usize,
    pub message: String,
}

impl CloneTuneMetrics {
    pub fn new(cfg: &CloneTuneConfig) -> Self {
        Self {
            state: if cfg.paused { "paused".into() } else { "waiting_data".into() },
            preset: cfg.preset.label().into(), step: 0, total_steps: cfg.steps_per_cycle as usize,
            total_trained_steps: 0, raw_progress: 0.0, smooth_progress: 0.0,
            ema_loss: None, ema_steps_per_sec: None, mem_mb: None, examples: 0,
            message: if cfg.paused { "Paused".into() } else { "Watching for Q&A data".into() },
        }
    }

    pub fn ingest(&mut self, ev: &TrainerTelemetry) {
        const ALPHA: f32 = 0.25;
        if !ev.state.is_empty() { self.state = ev.state.clone(); }
        if !ev.preset.is_empty() { self.preset = ev.preset.clone(); }
        self.step = ev.step;
        if ev.total_steps > 0 { self.total_steps = ev.total_steps; }
        self.total_trained_steps = ev.total_trained_steps.max(self.total_trained_steps);
        self.examples = ev.examples;
        if let Some(m) = ev.mem_mb { self.mem_mb = Some(m); }
        if !ev.message.is_empty() { self.message = ev.message.clone(); }
        if let Some(l) = ev.ema_loss.or(ev.loss) {
            self.ema_loss = Some(match self.ema_loss { Some(prev) => ALPHA * l + (1.0 - ALPHA) * prev, None => l });
        }
        if let Some(sps) = ev.steps_per_sec && sps > 0.0 {
            self.ema_steps_per_sec = Some(match self.ema_steps_per_sec { Some(prev) => ALPHA * sps + (1.0 - ALPHA) * prev, None => sps });
        }
        self.raw_progress = match self.state.as_str() {
            "saved" | "idle" if self.examples > 0 => 1.0,
            "training" if self.total_steps > 0 => (self.step as f32 / self.total_steps as f32).clamp(0.05, 1.0),
            "waiting_data" => 0.0,
            _ => self.raw_progress,
        };
        if self.state == "training" && self.step == 0 { self.smooth_progress = 0.05; }
        else { self.smooth_progress = ALPHA * self.raw_progress + (1.0 - ALPHA) * self.smooth_progress; }
    }

    /// Gently interpolates `smooth_progress` toward `raw_progress` on each TUI tick so the gauge glides.
    pub fn tick_smooth(&mut self) {
        let diff = self.raw_progress - self.smooth_progress;
        if diff.abs() < 0.005 { self.smooth_progress = self.raw_progress; }
        else { self.smooth_progress = (self.smooth_progress + diff * 0.18).clamp(0.0, 1.0); }
    }

    pub fn format_strip(&self) -> String {
        let pct = (self.smooth_progress * 100.0).round() as u32;
        let filled = ((self.smooth_progress * 8.0).round() as usize).min(8);
        let bar: String = "█".repeat(filled) + &"░".repeat(8 - filled);
        let loss_s = self.ema_loss.map(|l| format!(" | loss {l:.2}")).unwrap_or_default();
        let sps_s = self.ema_steps_per_sec.map(|s| format!(" | {s:.2} st/s")).unwrap_or_default();
        let mem_s = self.mem_mb.map(|m| format!(" | {m}MB")).unwrap_or_default();
        let st = self.state.to_ascii_uppercase();
        format!("Clone [{} | {st} {pct:>3}% {bar}{loss_s}{sps_s}{mem_s} | {} ex, {} st] (F4: tune)", self.preset, self.examples, self.total_trained_steps)
    }
}

pub fn try_acquire_trainer_lock(data_dir: &Path) -> Option<fs::File> {
    let run_dir = data_dir.join("run");
    let _ = fs::create_dir_all(&run_dir);
    let file = fs::OpenOptions::new().create(true).read(true).write(true).truncate(false).open(run_dir.join("clone_trainer.lock")).ok()?;
    file.try_lock().ok().map(|()| file)
}

/// Spawns one continuous background QLoRA trainer per `data_dir` (OS flock); secondary instances mirror telemetry.
pub fn spawn_continuous_clone_trainer(
    data_dir: PathBuf, dataset_path: PathBuf, clone_model: String,
    tune_cfg: CloneTuneConfig, tx: mpsc::UnboundedSender<TrainerTelemetry>,
) -> oneshot::Sender<()> {
    let (stop_tx, mut stop_rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        let live_cfg_path = CloneTuneConfig::live_config_path(&data_dir);
        let _ = tune_cfg.save_live_config(&live_cfg_path);
        let telem_path = data_dir.join("run").join("clone_trainer.telemetry.json");
        let Some(_lock_file) = try_acquire_trainer_lock(&data_dir) else {
            let _ = tx.send(TrainerTelemetry { state: "shared".into(), preset: tune_cfg.preset.label().into(), message: "Shared trainer active in another Mochi window".into(), ..Default::default() });
            let mut iv = tokio::time::interval(std::time::Duration::from_secs(2));
            loop {
                tokio::select! {
                    _ = &mut stop_rx => break,
                    _ = iv.tick() => if let Ok(raw) = fs::read_to_string(&telem_path) && let Ok(ev) = serde_json::from_str::<TrainerTelemetry>(&raw) { let _ = tx.send(ev); }
                }
            }
            return;
        };
        let clone_dir = clone_runtime_dir(&data_dir);
        let script = clone_dir.join("train_clone.py");
        if !script.exists() { let _ = tx.send(TrainerTelemetry { state: "unavailable".into(), preset: tune_cfg.preset.label().into(), message: "Clone runtime not synced; run setup".into(), ..Default::default() }); return; }
        let out_dir = CloneTuneConfig::adapter_output_dir(&data_dir);
        let mut cmd = if cfg!(target_os = "macos") && crate::setup::find_in_path("taskpolicy") { let mut c = Command::new("taskpolicy"); c.args(["-b", "uv"]); c } else { Command::new("uv") };
        cmd.args([
            "run", "--project", &clone_dir.display().to_string(), "python", &script.display().to_string(),
            "--dataset", &dataset_path.display().to_string(), "--model", &clone_model,
            "--output-dir", &out_dir.display().to_string(), "--preset", tune_cfg.preset.label(),
            "--config-file", &live_cfg_path.display().to_string(), "--continuous",
        ]).stdout(Stdio::piped()).stderr(Stdio::null()).kill_on_drop(true);
        let Ok(mut child) = cmd.spawn() else { let _ = tx.send(TrainerTelemetry { state: "unavailable".into(), preset: tune_cfg.preset.label().into(), message: "Could not launch uv clone trainer".into(), ..Default::default() }); return; };
        let Some(stdout) = child.stdout.take() else { return; };
        let mut lines = BufReader::new(stdout).lines();
        loop {
            tokio::select! {
                _ = &mut stop_rx => { let _ = child.kill().await; break; }
                line = lines.next_line() => match line {
                    Ok(Some(raw)) => if let Ok(ev) = serde_json::from_str::<TrainerTelemetry>(raw.trim()) { let _ = fs::write(&telem_path, raw.trim()); let _ = tx.send(ev); },
                    _ => break,
                }
            }
        }
    });
    stop_tx
}
