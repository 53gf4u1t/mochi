"""Cross-platform continuous QLoRA SFT trainer for Mochi's taste Clone (Apple Silicon MLX & NVIDIA CUDA)."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import platform
import re
import resource
import shutil
import signal
import sys
import time
from pathlib import Path


def detect_backend(requested: str = "auto") -> str:
    req = (requested or "auto").strip().lower()
    if req in ("mlx", "cuda"):
        return req
    if platform.system() == "Darwin" and platform.machine().lower() in ("arm64", "aarch64"):
        return "mlx"
    if shutil.which("nvidia-smi") is not None:
        return "cuda"
    return "unsupported"

PRESETS: dict[str, dict] = {
    "feather": {
        "rank": 4,
        "target_modules": ["q_proj", "v_proj"],
        "max_seq_length": 384,
        "batch_size": 1,
        "grad_accum": 1,
        "steps_per_cycle": 4,
        "step_cooldown_ms": 800,
        "poll_sec": 15.0,
        "mlx_cache_mb": 256,
        "grad_checkpoint": True,
    },
    "balanced": {
        "rank": 8,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "max_seq_length": 512,
        "batch_size": 1,
        "grad_accum": 2,
        "steps_per_cycle": 12,
        "step_cooldown_ms": 200,
        "poll_sec": 8.0,
        "mlx_cache_mb": 512,
        "grad_checkpoint": True,
    },
    "fast": {
        "rank": 16,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "max_seq_length": 1024,
        "batch_size": 2,
        "grad_accum": 4,
        "steps_per_cycle": 32,
        "step_cooldown_ms": 0,
        "poll_sec": 3.0,
        "mlx_cache_mb": 1536,
        "grad_checkpoint": False,
    },
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Continuous ultra-light QLoRA trainer for Mochi's local Clone.")
    p.add_argument("--dataset", type=Path, required=True, help="Path to clone_training.jsonl")
    p.add_argument("--backend", choices=["auto", "mlx", "cuda"], default="auto", help="Training backend (auto detects Apple Silicon MLX or NVIDIA CUDA)")
    p.add_argument("--model", default="mlx-community/Qwen3.5-2B-OptiQ-4bit", help="Base model ID (MLX or HF repo)")
    p.add_argument("--output-dir", type=Path, default=Path("outputs/mochi-clone-lora"))
    p.add_argument("--preset", choices=["feather", "balanced", "fast", "custom"], default="feather")
    p.add_argument("--rank", type=int, default=None)
    p.add_argument("--max-seq-length", type=int, default=None)
    p.add_argument("--max-steps", "--steps-per-cycle", dest="steps_per_cycle", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--step-cooldown-ms", type=int, default=None)
    p.add_argument("--poll-sec", type=float, default=None)
    p.add_argument("--mlx-cache-mb", type=int, default=None)
    p.add_argument("--cooldown-sec", type=float, default=0.0)
    p.add_argument("--no-grad-checkpoint", action="store_true")
    p.add_argument("--config-file", type=Path, default=None, help="Optional live-reloaded JSON tune config")
    p.add_argument("--continuous", action="store_true", help="Run continuously in background emitting NDJSON")
    p.add_argument("--max-cycles", type=int, default=0, help="Stop after N cycles (0 = run until killed)")
    p.add_argument("--dry-run", action="store_true", help="Validate dataset and print config without loading MLX")
    return p.parse_args()


def resolve_tune_cfg(args: argparse.Namespace) -> dict:
    base = dict(PRESETS.get(args.preset, PRESETS["feather"]))
    cfg = {
        "preset": args.preset,
        "paused": False,
        **base,
    }
    if args.config_file and args.config_file.exists():
        try:
            raw = json.loads(args.config_file.read_text(encoding="utf-8"))
            p_name = str(raw.get("preset", cfg["preset"])).lower()
            if p_name in PRESETS:
                cfg.update(PRESETS[p_name])
            cfg["preset"] = p_name
            cfg["paused"] = bool(raw.get("paused", False))
            if p_name == "custom":
                for k in ("rank", "max_seq_length", "batch_size", "grad_accum", "steps_per_cycle", "step_cooldown_ms", "poll_sec", "mlx_cache_mb", "grad_checkpoint"):
                    if k in raw and raw[k] is not None:
                        cfg[k] = raw[k]
                if cfg["rank"] <= 4:
                    cfg["target_modules"] = ["q_proj", "v_proj"]
                elif cfg["rank"] <= 8:
                    cfg["target_modules"] = ["q_proj", "k_proj", "v_proj", "o_proj"]
                else:
                    cfg["target_modules"] = PRESETS["fast"]["target_modules"]
        except Exception:
            pass
    for key in ("rank", "max_seq_length", "batch_size", "grad_accum", "steps_per_cycle", "step_cooldown_ms", "poll_sec", "mlx_cache_mb"):
        val = getattr(args, key, None)
        if val is not None:
            cfg[key] = val
    if args.no_grad_checkpoint:
        cfg["grad_checkpoint"] = False
    return cfg


def load_jsonl_messages(path: Path, allow_missing: bool = False, skip_corrupt: bool = True) -> list[dict]:
    if not path.exists():
        if allow_missing:
            return []
        raise FileNotFoundError(f"Training dataset not found: {path}")
    records: list[dict] = []
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for idx, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                if skip_corrupt:
                    continue
                raise
            msgs = obj.get("messages") if isinstance(obj, dict) else None
            if not isinstance(msgs, list) or len(msgs) < 2:
                if skip_corrupt:
                    continue
                raise ValueError(f"Line {idx}: expected chat 'messages' array with >= 2 turns")
            records.append(obj)
    if not records and not allow_missing:
        raise ValueError(f"Dataset {path} contains 0 training records")
    return records


def summarize_sources(records: list[dict]) -> dict[str, int]:
    counts = {"companion_qa": 0, "escalation_verdict": 0, "contradiction_resolution": 0, "with_causal_think": 0}
    for rec in records:
        src = rec.get("source", "")
        if src == "orchestrator_qa":
            src = "companion_qa"
        if src in counts:
            counts[src] += 1
        last = rec["messages"][-1].get("content", "")
        if isinstance(last, str) and "<think>" in last and "</think>" in last:
            counts["with_causal_think"] += 1
    return counts


def current_mem_mb() -> int:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux reports KiB
    return int(rss / (1024 * 1024)) if sys.platform == "darwin" else int(rss / 1024)


def emit(event: dict) -> None:
    print(json.dumps(event), flush=True)


def run_continuous_dry(args: argparse.Namespace, cfg: dict) -> None:
    records = load_jsonl_messages(args.dataset, allow_missing=True)
    steps = max(1, int(cfg["steps_per_cycle"]))
    ema_loss = 2.0
    for s in range(1, steps + 1):
        loss = max(0.3, 2.0 - 0.2 * s)
        ema_loss = 0.25 * loss + 0.75 * ema_loss
        emit({
            "state": "training",
            "preset": cfg["preset"],
            "step": s,
            "total_steps": steps,
            "total_trained_steps": s,
            "loss": round(loss, 4),
            "ema_loss": round(ema_loss, 4),
            "steps_per_sec": 1.0,
            "mem_mb": current_mem_mb(),
            "examples": len(records),
            "message": f"dry-run step {s}/{steps}",
        })
    emit({
        "state": "idle",
        "preset": cfg["preset"],
        "step": steps,
        "total_steps": steps,
        "total_trained_steps": steps,
        "loss": round(ema_loss, 4),
        "ema_loss": round(ema_loss, 4),
        "steps_per_sec": 1.0,
        "mem_mb": current_mem_mb(),
        "examples": len(records),
        "message": "dry-run cycle complete",
    })


def has_vision_records(records: list[dict]) -> bool:
    for rec in records:
        if rec.get("images"):
            return True
        for m in rec.get("messages", []):
            if isinstance(m.get("content"), list):
                return True
    return False


def find_existing_mlx_adapter(output_dir: Path) -> Path | None:
    for base in (output_dir, output_dir / "adapters"):
        for name in ("adapters.safetensors", "adapter_model.safetensors"):
            cand = base / name
            if cand.is_file() and cand.stat().st_size > 0:
                return cand
    return None


def resolve_local_model_path(model_id: str, allow_patterns: list[str] | None = None) -> str:
    """Resolve an already-cached local HF snapshot first so micro-cycles stay 100% offline once downloaded."""
    if Path(model_id).exists():
        return model_id
    try:
        from huggingface_hub import snapshot_download  # type: ignore[import-not-found]
        return str(snapshot_download(model_id, allow_patterns=allow_patterns, local_files_only=True))
    except Exception:
        return model_id


def format_trainer_error(exc: Exception, model_id: str, retry_sec: float | None = None) -> str:
    raw = str(exc)
    low = raw.lower()
    if "connection refused" in low or "connecterror" in low or "localentrynotfounderror" in low or "cannot find the appropriate snapshot" in low:
        proxies = [f"{k}={os.environ[k]}" for k in ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "https_proxy", "http_proxy", "all_proxy", "HF_ENDPOINT") if os.environ.get(k)]
        proxy_hint = f" (active env: {', '.join(proxies)})" if proxies else " (check internet or local proxy settings)"
        retry = f"; retrying in {int(retry_sec)}s" if retry_sec else ""
        return f"Offline/network error loading '{model_id}': connection refused{proxy_hint}{retry}"
    first = raw.splitlines()[0].strip() if raw.strip() else exc.__class__.__name__
    return f"Trainer error: {first}"


def extract_mlx_loss(res: object, captured_out: str) -> float | None:
    for attr in ("training_loss", "loss"):
        v = getattr(res, attr, None)
        if isinstance(v, (int, float)):
            return float(v)
    if isinstance(res, dict):
        for k in ("training_loss", "train_loss", "loss"):
            if isinstance(res.get(k), (int, float)):
                return float(res[k])
    last: float | None = None
    for line in captured_out.splitlines():
        clean = re.sub(r"\x1b\[[0-9;]*m", "", line)
        m = re.match(r"^\s*\d+\s+(\d+(?:\.\d+)?)\b", clean)
        if m:
            last = float(m.group(1))
    return last


def sleep_interruptible(seconds: float, should_stop) -> None:
    end = time.monotonic() + max(0.0, seconds)
    while time.monotonic() < end and not should_stop():
        time.sleep(min(0.25, max(0.0, end - time.monotonic())))


def train_cycle_mlx(
    args: argparse.Namespace,
    cfg: dict,
    records: list[dict],
    total_steps_done: int,
    ema_loss: float | None,
    should_stop=lambda: False,
) -> tuple[int, float | None]:
    import gc
    import mlx.core as mx  # type: ignore[import-not-found]
    import mlx_lm.utils as mlx_lm_utils  # type: ignore[import-not-found]
    import mlx_tune  # type: ignore[import-not-found]
    from mlx_tune import FastLanguageModel, SFTConfig, SFTTrainer  # type: ignore[import-not-found]

    cache_bytes = max(64, int(cfg["mlx_cache_mb"])) * 1024 * 1024
    if hasattr(mx, "set_cache_limit"):
        mx.set_cache_limit(cache_bytes)
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()

    allow_pats = getattr(mlx_lm_utils, "DEFAULT_ALLOW_PATTERNS", None)
    model_source = resolve_local_model_path(args.model, allow_patterns=allow_pats)
    is_cached = Path(model_source).exists()
    emit({
        "state": "loading",
        "preset": cfg["preset"],
        "step": 0,
        "total_steps": max(1, int(cfg["steps_per_cycle"])),
        "total_trained_steps": total_steps_done,
        "loss": ema_loss,
        "ema_loss": ema_loss,
        "mem_mb": current_mem_mb(),
        "examples": len(records),
        "message": f"Loading cached {args.model}" if is_cached else f"Downloading {args.model} from HuggingFace Hub...",
    })
    model_cls = getattr(mlx_tune, "FastVisionModel", FastLanguageModel) if has_vision_records(records) else FastLanguageModel
    with contextlib.redirect_stdout(sys.stderr):
        model, tokenizer = model_cls.from_pretrained(
            model_name=model_source,
            max_seq_length=int(cfg["max_seq_length"]),
            load_in_4bit=True,
        )
        model = model_cls.get_peft_model(
            model,
            r=int(cfg["rank"]),
            target_modules=list(cfg["target_modules"]),
            lora_alpha=int(cfg["rank"]) * 2,
            lora_dropout=0,
            bias="none",
            use_gradient_checkpointing="unsloth" if cfg.get("grad_checkpoint", True) else False,
            random_state=42,
        )

    # CRITICAL: Resume previously learned LoRA weights across cycles instead of wiping learned weights!
    existing_adapter = find_existing_mlx_adapter(args.output_dir)
    resumed = False
    if existing_adapter is not None:
        try:
            if hasattr(model, "load_weights"):
                model.load_weights(str(existing_adapter), strict=False)
                resumed = True
        except Exception as exc:
            print(f"[mochi-clone] warning: could not resume adapter {existing_adapter}: {exc}", file=sys.stderr, flush=True)

    texts = [tokenizer.apply_chat_template(rec["messages"], tokenize=False, add_generation_prompt=False) for rec in records]
    # Pass plain list[dict] directly to avoid `datasets`/`dill` Pickler crashes on Python 3.14+.
    dataset = [{"text": t} for t in texts]
    steps = max(1, int(cfg["steps_per_cycle"]))
    cooldown_s = max(0.0, float(cfg["step_cooldown_ms"]) / 1000.0)
    t_start = time.monotonic()

    emit({
        "state": "training",
        "preset": cfg["preset"],
        "step": 0,
        "total_steps": steps,
        "total_trained_steps": total_steps_done,
        "loss": ema_loss,
        "ema_loss": ema_loss,
        "steps_per_sec": 0.0,
        "mem_mb": current_mem_mb(),
        "examples": len(records),
        "message": f"Starting {steps}-step {cfg['preset']} micro-cycle ({'resumed' if resumed else 'fresh'})",
    })

    # When step_cooldown_ms > 0, pace training in small thermal micro-bursts so Apple Silicon stays cool & quiet.
    sub_chunk = 1 if cooldown_s >= 0.25 else steps
    done_in_cycle = 0
    raw_loss = None
    try:
        while done_in_cycle < steps and not should_stop():
            chunk_steps = min(sub_chunk, steps - done_in_cycle)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                trainer = SFTTrainer(
                    model=model,
                    tokenizer=tokenizer,
                    train_dataset=dataset,
                    dataset_text_field="text",
                    max_seq_length=int(cfg["max_seq_length"]),
                    args=SFTConfig(
                        per_device_train_batch_size=int(cfg["batch_size"]),
                        gradient_accumulation_steps=int(cfg["grad_accum"]),
                        gradient_checkpointing=bool(cfg.get("grad_checkpoint", True)),
                        warmup_steps=1 if (total_steps_done == 0 and done_in_cycle == 0) else 0,
                        max_steps=chunk_steps,
                        learning_rate=1e-4,
                        bf16=True,
                        logging_steps=1,
                        output_dir=str(args.output_dir),
                    ),
                )
                res = trainer.train()
            captured = buf.getvalue()
            if captured:
                print(captured, file=sys.stderr, end="", flush=True)
            step_loss = extract_mlx_loss(res, captured)
            if isinstance(step_loss, (int, float)):
                raw_loss = float(step_loss)
                ema_loss = raw_loss if ema_loss is None else (0.25 * raw_loss + 0.75 * ema_loss)
            done_in_cycle += chunk_steps
            total_steps_done += chunk_steps
            elapsed = max(0.01, time.monotonic() - t_start)
            emit({
                "state": "training",
                "preset": cfg["preset"],
                "step": done_in_cycle,
                "total_steps": steps,
                "total_trained_steps": total_steps_done,
                "loss": round(raw_loss, 4) if raw_loss is not None else None,
                "ema_loss": round(ema_loss, 4) if ema_loss is not None else None,
                "steps_per_sec": round(done_in_cycle / elapsed, 3),
                "mem_mb": current_mem_mb(),
                "examples": len(records),
                "message": f"mlx step {done_in_cycle}/{steps}",
            })
            if cooldown_s > 0 and done_in_cycle < steps:
                sleep_interruptible(cooldown_s, should_stop)

        args.output_dir.mkdir(parents=True, exist_ok=True)
        with contextlib.redirect_stdout(sys.stderr):
            model.save_pretrained(str(args.output_dir))
    finally:
        del model, tokenizer
        gc.collect()
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()

    elapsed = max(0.01, time.monotonic() - t_start)
    emit({
        "state": "saved",
        "preset": cfg["preset"],
        "step": done_in_cycle,
        "total_steps": steps,
        "total_trained_steps": total_steps_done,
        "loss": round(raw_loss, 4) if raw_loss is not None else None,
        "ema_loss": round(ema_loss, 4) if ema_loss is not None else None,
        "steps_per_sec": round(done_in_cycle / elapsed, 3),
        "mem_mb": current_mem_mb(),
        "examples": len(records),
        "message": f"Saved LoRA adapter ({total_steps_done} steps total)",
    })
    return total_steps_done, ema_loss


def train_cycle_cuda(
    args: argparse.Namespace,
    cfg: dict,
    records: list[dict],
    total_steps_done: int,
    ema_loss: float | None,
    should_stop=lambda: False,
) -> tuple[int, float | None]:
    """NVIDIA CUDA 4-bit NF4 QLoRA micro-cycle trainer (bitsandbytes + peft, text & VLM multimodal)."""
    import gc
    import torch  # type: ignore[import-not-found]
    from peft import LoraConfig, PeftModel, get_peft_model  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer, BitsAndBytesConfig  # type: ignore[import-not-found]

    if not torch.cuda.is_available():
        raise RuntimeError("NVIDIA CUDA GPU not available; local QLoRA training requires Apple Silicon (MLX) or CUDA.")
    model_id = "Qwen/Qwen3.5-2B" if args.model.startswith("mlx-community/") else args.model
    model_source = resolve_local_model_path(model_id)
    is_vision = has_vision_records(records)
    steps = max(1, int(cfg["steps_per_cycle"]))
    cooldown_s = max(0.0, int(cfg["step_cooldown_ms"]) / 1000.0)
    emit({"state": "loading", "preset": cfg["preset"], "step": 0, "total_steps": steps, "total_trained_steps": total_steps_done, "mem_mb": current_mem_mb(), "examples": len(records), "message": f"Loading {model_id} (cuda nf4 {'vlm' if is_vision else 'text'} {cfg['preset']} r={cfg['rank']})"})

    base = None
    model = None
    opt = None
    try:
        qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
        processor = AutoProcessor.from_pretrained(model_source) if is_vision else None
        tok = processor.tokenizer if (processor is not None and hasattr(processor, "tokenizer")) else AutoTokenizer.from_pretrained(model_source)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        if is_vision:
            from transformers import AutoModelForImageTextToText  # type: ignore[import-not-found]
            base = AutoModelForImageTextToText.from_pretrained(model_source, quantization_config=qcfg, device_map="auto")
        else:
            base = AutoModelForCausalLM.from_pretrained(model_source, quantization_config=qcfg, device_map="auto")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        if (args.output_dir / "adapter_config.json").exists():
            model = PeftModel.from_pretrained(base, str(args.output_dir), is_trainable=True)
        else:
            lora_cfg = LoraConfig(r=int(cfg["rank"]), lora_alpha=int(cfg["rank"]) * 2, target_modules=list(cfg["target_modules"]), task_type="CAUSAL_LM")
            model = get_peft_model(base, lora_cfg)
        if cfg.get("grad_checkpoint") and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

        def render_msgs(msgs: list[dict], add_gen: bool) -> str:
            if processor is not None and hasattr(processor, "apply_chat_template"):
                return processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_gen)
            if hasattr(tok, "apply_chat_template"):
                return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_gen)
            return "\n".join(str(m.get("content", "")) for m in msgs)

        samples: list[tuple[str, str, list]] = []
        for rec in records:
            msgs = rec.get("messages") or []
            imgs: list = []
            if is_vision:
                from PIL import Image  # type: ignore[import-not-found]
                for m in msgs:
                    if isinstance(m.get("content"), list):
                        for part in m["content"]:
                            if isinstance(part, dict) and part.get("type") == "image_url":
                                u = (part.get("image_url") or {}).get("url", "")
                                p = Path(u.removeprefix("file://"))
                                if p.is_file():
                                    imgs.append(Image.open(p).convert("RGB"))
            full_txt = render_msgs(msgs, add_gen=False)
            prompt_prefix = render_msgs(msgs[:-1], add_gen=True) if len(msgs) >= 2 else ""
            if full_txt.strip():
                samples.append((full_txt, prompt_prefix, imgs))
        if not samples:
            return total_steps_done, ema_loss

        for s in range(1, steps + 1):
            if should_stop():
                break
            txt, prefix, imgs = samples[(total_steps_done + s - 1) % len(samples)]
            if processor is not None and imgs:
                batch = processor(text=[txt], images=imgs, return_tensors="pt", truncation=True, max_length=int(cfg["max_seq_length"]))
                prefix_len = len(processor(text=[prefix], images=imgs, return_tensors="pt", truncation=True, max_length=int(cfg["max_seq_length"]))["input_ids"][0]) if prefix else 0
            else:
                batch = tok(txt, return_tensors="pt", truncation=True, max_length=int(cfg["max_seq_length"]))
                prefix_len = len(tok(prefix, return_tensors="pt", truncation=True, max_length=int(cfg["max_seq_length"]))["input_ids"][0]) if prefix else 0
            batch = {k: (v.to("cuda") if hasattr(v, "to") else v) for k, v in batch.items()}
            # Mask prompt/system tokens with -100 so loss only trains on assistant turns.
            labels = batch["input_ids"].clone()
            if 0 < prefix_len < labels.shape[1]:
                labels[:, :prefix_len] = -100
            out = model(**batch, labels=labels)
            loss_val = float(out.loss.detach().cpu().item())
            opt.zero_grad()
            out.loss.backward()
            opt.step()
            ema_loss = loss_val if ema_loss is None else (0.3 * loss_val + 0.7 * ema_loss)
            total_steps_done += 1
            emit({"state": "training", "preset": cfg["preset"], "step": s, "total_steps": steps, "total_trained_steps": total_steps_done, "loss": round(loss_val, 4), "ema_loss": round(ema_loss, 4), "mem_mb": current_mem_mb(), "examples": len(records), "message": f"cuda step {s}/{steps} loss={loss_val:.3f}"})
            if cooldown_s > 0:
                sleep_interruptible(cooldown_s, should_stop)

        model.save_pretrained(str(args.output_dir))
    finally:
        del opt, model, base
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return total_steps_done, ema_loss


def train_cycle(args: argparse.Namespace, cfg: dict, records: list[dict], backend: str, total_steps_done: int, ema_loss: float | None, should_stop=lambda: False) -> tuple[int, float | None]:
    if backend == "mlx":
        return train_cycle_mlx(args, cfg, records, total_steps_done, ema_loss, should_stop)
    return train_cycle_cuda(args, cfg, records, total_steps_done, ema_loss, should_stop)


def main() -> None:
    args = parse_args()
    cfg = resolve_tune_cfg(args)
    backend = detect_backend(args.backend)

    if backend == "unsupported":
        msg = "Local QLoRA training requires Apple Silicon (MLX) or an NVIDIA CUDA GPU; Clone continues learning via RAG."
        if args.dry_run:
            print(json.dumps({"status": "unsupported", "backend": "unsupported", "reason": msg}, indent=2))
        else:
            emit({"state": "unavailable", "preset": cfg["preset"], "step": 0, "total_steps": 0, "total_trained_steps": 0, "mem_mb": current_mem_mb(), "examples": 0, "message": msg})
        return

    if args.dry_run:
        if args.continuous:
            run_continuous_dry(args, cfg)
            return
        records = load_jsonl_messages(args.dataset)
        sources = summarize_sources(records)
        resolved_model = "Qwen/Qwen3.5-2B" if (backend == "cuda" and args.model.startswith("mlx-community/")) else args.model
        out_cfg = {
            "backend": backend,
            "base_model": resolved_model,
            "load_in_4bit": True,
            "preset": cfg["preset"],
            "lora_r": cfg["rank"],
            "lora_alpha": cfg["rank"] * 2,
            "target_modules": cfg["target_modules"],
            "max_seq_length": cfg["max_seq_length"],
            "per_device_train_batch_size": cfg["batch_size"],
            "gradient_accumulation_steps": cfg["grad_accum"],
            "steps_per_cycle": cfg["steps_per_cycle"],
            "step_cooldown_ms": cfg["step_cooldown_ms"],
            "mlx_cache_mb": cfg["mlx_cache_mb"],
            "grad_checkpoint": cfg["grad_checkpoint"],
            "records": len(records),
            "sources": sources,
            "output_dir": str(args.output_dir),
        }
        print(json.dumps({"status": "dry_run_ok", "config": out_cfg}, indent=2))
        return

    # Lowest CPU niceness so continuous fine-tuning never lags interactive apps.
    if hasattr(os, "nice"):
        try:
            os.nice(19)
        except OSError:
            pass

    stop_flag = False

    def _handle_stop(_sig: int, _frame: object) -> None:
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    if not args.continuous:
        records = load_jsonl_messages(args.dataset)
        train_cycle(args, cfg, records, backend, 0, None)
        if args.cooldown_sec > 0:
            time.sleep(args.cooldown_sec)
        return

    cycles = 0
    total_steps_done = 0
    ema_loss: float | None = None
    last_trained_count = 0
    consecutive_errors = 0

    while not stop_flag:
        cfg = resolve_tune_cfg(args)
        if cfg.get("paused"):
            emit({
                "state": "paused",
                "preset": cfg["preset"],
                "step": 0,
                "total_steps": int(cfg["steps_per_cycle"]),
                "total_trained_steps": total_steps_done,
                "ema_loss": round(ema_loss, 4) if ema_loss is not None else None,
                "mem_mb": current_mem_mb(),
                "examples": last_trained_count,
                "message": "Paused by user (press p in Clone view to resume)",
            })
            sleep_interruptible(max(1.0, float(cfg["poll_sec"])), lambda: stop_flag)
            continue

        try:
            records = load_jsonl_messages(args.dataset, allow_missing=True, skip_corrupt=True)
        except Exception as exc:
            emit({
                "state": "waiting_data",
                "preset": cfg["preset"],
                "step": 0,
                "total_steps": int(cfg["steps_per_cycle"]),
                "total_trained_steps": total_steps_done,
                "mem_mb": current_mem_mb(),
                "examples": last_trained_count,
                "message": f"Dataset read error (retrying): {exc}",
            })
            sleep_interruptible(max(2.0, float(cfg["poll_sec"])), lambda: stop_flag)
            continue
        if not records:
            emit({
                "state": "waiting_data",
                "preset": cfg["preset"],
                "step": 0,
                "total_steps": int(cfg["steps_per_cycle"]),
                "total_trained_steps": total_steps_done,
                "ema_loss": None,
                "mem_mb": current_mem_mb(),
                "examples": 0,
                "message": "Waiting for Q&A / verdict examples",
            })
            sleep_interruptible(max(2.0, float(cfg["poll_sec"])), lambda: stop_flag)
            continue

        # Run a micro-cycle when new examples arrive OR gently refine while below 3x dataset steps
        target_floor = len(records) * 3
        sleep_sec = max(2.0, float(cfg["poll_sec"]))
        if len(records) > last_trained_count or total_steps_done < target_floor:
            try:
                total_steps_done, ema_loss = train_cycle(args, cfg, records, backend, total_steps_done, ema_loss, should_stop=lambda: stop_flag)
                last_trained_count = len(records)
                cycles += 1
                consecutive_errors = 0
            except ImportError as exc:
                emit({
                    "state": "unavailable",
                    "preset": cfg["preset"],
                    "step": 0,
                    "total_steps": int(cfg["steps_per_cycle"]),
                    "total_trained_steps": total_steps_done,
                    "mem_mb": current_mem_mb(),
                    "examples": len(records),
                    "message": f"{backend} runtime unavailable ({exc}); run `mochi setup`",
                })
                return
            except Exception as exc:
                consecutive_errors += 1
                sleep_sec = min(300.0, max(sleep_sec, 15.0 * (2 ** min(consecutive_errors - 1, 5))))
                emit({
                    "state": "error",
                    "preset": cfg["preset"],
                    "step": 0,
                    "total_steps": int(cfg["steps_per_cycle"]),
                    "total_trained_steps": total_steps_done,
                    "mem_mb": current_mem_mb(),
                    "examples": len(records),
                    "message": format_trainer_error(exc, args.model, retry_sec=sleep_sec),
                })
        else:
            emit({
                "state": "idle",
                "preset": cfg["preset"],
                "step": int(cfg["steps_per_cycle"]),
                "total_steps": int(cfg["steps_per_cycle"]),
                "total_trained_steps": total_steps_done,
                "ema_loss": round(ema_loss, 4) if ema_loss is not None else None,
                "mem_mb": current_mem_mb(),
                "examples": len(records),
                "message": "Up to date — watching for new turns",
            })

        if args.max_cycles > 0 and cycles >= args.max_cycles:
            break
        sleep_interruptible(sleep_sec, lambda: stop_flag)


if __name__ == "__main__":
    main()
