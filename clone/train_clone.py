"""Cross-platform continuous QLoRA SFT trainer for Mochi's taste Clone (Apple Silicon MLX & NVIDIA CUDA)."""

from __future__ import annotations

import argparse
import json
import os
import platform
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


def load_jsonl_messages(path: Path, allow_missing: bool = False) -> list[dict]:
    if not path.exists():
        if allow_missing:
            return []
        raise FileNotFoundError(f"Training dataset not found: {path}")
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            msgs = obj.get("messages")
            if not isinstance(msgs, list) or len(msgs) < 2:
                raise ValueError(f"Line {idx}: expected chat 'messages' array with >= 2 turns")
            records.append(obj)
    if not records and not allow_missing:
        raise ValueError(f"Dataset {path} contains 0 training records")
    return records


def summarize_sources(records: list[dict]) -> dict[str, int]:
    counts = {"orchestrator_qa": 0, "escalation_verdict": 0, "contradiction_resolution": 0, "with_causal_think": 0}
    for rec in records:
        src = rec.get("source", "")
        if src in counts:
            counts[src] += 1
        last = rec["messages"][-1].get("content", "")
        if "<think>" in last and "</think>" in last:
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


def train_cycle_mlx(args: argparse.Namespace, cfg: dict, records: list[dict], total_steps_done: int, ema_loss: float | None) -> tuple[int, float | None]:
    import mlx.core as mx  # type: ignore[import-not-found]
    from datasets import Dataset  # type: ignore[import-not-found]
    import mlx_tune  # type: ignore[import-not-found]
    from mlx_tune import FastLanguageModel, SFTConfig, SFTTrainer  # type: ignore[import-not-found]

    cache_bytes = max(64, int(cfg["mlx_cache_mb"])) * 1024 * 1024
    if hasattr(mx, "set_cache_limit"):
        mx.set_cache_limit(cache_bytes)
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()

    model_cls = getattr(mlx_tune, "FastVisionModel", FastLanguageModel) if has_vision_records(records) else FastLanguageModel
    model, tokenizer = model_cls.from_pretrained(
        model_name=args.model,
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

    texts = [tokenizer.apply_chat_template(rec["messages"], tokenize=False, add_generation_prompt=False) for rec in records]
    dataset = Dataset.from_dict({"text": texts})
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
        "message": f"Starting {steps}-step {cfg['preset']} micro-cycle",
    })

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
            warmup_steps=1,
            max_steps=steps,
            learning_rate=1e-4,
            bf16=True,
            logging_steps=1,
            output_dir=str(args.output_dir),
        ),
    )
    res = trainer.train()
    elapsed = max(0.01, time.monotonic() - t_start)
    raw_loss = getattr(res, "training_loss", None)
    if isinstance(raw_loss, (int, float)):
        ema_loss = raw_loss if ema_loss is None else (0.25 * float(raw_loss) + 0.75 * ema_loss)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output_dir))
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()

    total_steps_done += steps
    emit({
        "state": "saved",
        "preset": cfg["preset"],
        "step": steps,
        "total_steps": steps,
        "total_trained_steps": total_steps_done,
        "loss": round(float(raw_loss), 4) if isinstance(raw_loss, (int, float)) else None,
        "ema_loss": round(ema_loss, 4) if ema_loss is not None else None,
        "steps_per_sec": round(steps / elapsed, 3),
        "mem_mb": current_mem_mb(),
        "examples": len(records),
        "message": f"Saved LoRA adapter ({total_steps_done} steps total)",
    })
    if cooldown_s > 0:
        time.sleep(cooldown_s * steps)
    return total_steps_done, ema_loss


def train_cycle_cuda(
    args: argparse.Namespace,
    cfg: dict,
    records: list[dict],
    total_steps_done: int,
    ema_loss: float | None,
) -> tuple[int, float | None]:
    """NVIDIA CUDA 4-bit NF4 QLoRA micro-cycle trainer (bitsandbytes + peft, text & VLM multimodal)."""
    import torch  # type: ignore[import-not-found]
    from peft import LoraConfig, PeftModel, get_peft_model  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer, BitsAndBytesConfig  # type: ignore[import-not-found]

    if not torch.cuda.is_available():
        raise RuntimeError("NVIDIA CUDA GPU not available; local QLoRA training requires Apple Silicon (MLX) or CUDA.")
    model_id = "Qwen/Qwen3.5-2B" if args.model.startswith("mlx-community/") else args.model
    is_vision = has_vision_records(records)
    steps = max(1, int(cfg["steps_per_cycle"]))
    cooldown_s = max(0.0, int(cfg["step_cooldown_ms"]) / 1000.0)
    emit({"state": "loading", "preset": cfg["preset"], "step": 0, "total_steps": steps, "total_trained_steps": total_steps_done, "mem_mb": current_mem_mb(), "examples": len(records), "message": f"Loading {model_id} (cuda nf4 {'vlm' if is_vision else 'text'} {cfg['preset']} r={cfg['rank']})"})

    qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    processor = AutoProcessor.from_pretrained(model_id) if is_vision else None
    tok = processor.tokenizer if (processor is not None and hasattr(processor, "tokenizer")) else AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if is_vision:
        from transformers import AutoModelForImageTextToText  # type: ignore[import-not-found]
        base = AutoModelForImageTextToText.from_pretrained(model_id, quantization_config=qcfg, device_map="auto")
    else:
        base = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=qcfg, device_map="auto")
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

    samples: list[tuple[str, list]] = []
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
        t = (processor.apply_chat_template(msgs, tokenize=False) if (processor is not None and hasattr(processor, "apply_chat_template"))
             else tok.apply_chat_template(msgs, tokenize=False) if hasattr(tok, "apply_chat_template")
             else "\n".join(str(m.get("content", "")) for m in msgs))
        if t.strip():
            samples.append((t, imgs))
    if not samples:
        return total_steps_done, ema_loss

    for s in range(1, steps + 1):
        txt, imgs = samples[(total_steps_done + s - 1) % len(samples)]
        if processor is not None and imgs:
            batch = processor(text=[txt], images=imgs, return_tensors="pt", truncation=True, max_length=int(cfg["max_seq_length"]))
        else:
            batch = tok(txt, return_tensors="pt", truncation=True, max_length=int(cfg["max_seq_length"]))
        batch = {k: (v.to("cuda") if hasattr(v, "to") else v) for k, v in batch.items()}
        out = model(**batch, labels=batch["input_ids"])
        loss_val = float(out.loss.detach().cpu().item())
        opt.zero_grad()
        out.loss.backward()
        opt.step()
        ema_loss = loss_val if ema_loss is None else (0.3 * loss_val + 0.7 * ema_loss)
        total_steps_done += 1
        emit({"state": "training", "preset": cfg["preset"], "step": s, "total_steps": steps, "total_trained_steps": total_steps_done, "loss": round(loss_val, 4), "ema_loss": round(ema_loss, 4), "mem_mb": current_mem_mb(), "examples": len(records), "message": f"cuda step {s}/{steps} loss={loss_val:.3f}"})
        if cooldown_s > 0:
            time.sleep(cooldown_s)

    model.save_pretrained(str(args.output_dir))
    return total_steps_done, ema_loss


def train_cycle(args: argparse.Namespace, cfg: dict, records: list[dict], backend: str, total_steps_done: int, ema_loss: float | None) -> tuple[int, float | None]:
    if backend == "mlx":
        return train_cycle_mlx(args, cfg, records, total_steps_done, ema_loss)
    return train_cycle_cuda(args, cfg, records, total_steps_done, ema_loss)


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
                "message": "Paused by user (F4 to resume)",
            })
            time.sleep(max(1.0, float(cfg["poll_sec"])))
            continue

        records = load_jsonl_messages(args.dataset, allow_missing=True)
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
            time.sleep(max(2.0, float(cfg["poll_sec"])))
            continue

        # Run a micro-cycle when new examples arrive OR gently refine while below 3x dataset steps
        target_floor = len(records) * 3
        if len(records) > last_trained_count or total_steps_done < target_floor:
            try:
                total_steps_done, ema_loss = train_cycle(args, cfg, records, backend, total_steps_done, ema_loss)
                last_trained_count = len(records)
                cycles += 1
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
                emit({
                    "state": "error",
                    "preset": cfg["preset"],
                    "step": 0,
                    "total_steps": int(cfg["steps_per_cycle"]),
                    "total_trained_steps": total_steps_done,
                    "mem_mb": current_mem_mb(),
                    "examples": len(records),
                    "message": f"Trainer error: {exc}",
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
        time.sleep(max(2.0, float(cfg["poll_sec"])))


if __name__ == "__main__":
    main()
