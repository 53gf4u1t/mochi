"""Gentle Apple Silicon QLoRA SFT trainer for Mochi's 4B taste Clone."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Mochi's local Clone gently on Apple Silicon.")
    p.add_argument("--dataset", type=Path, required=True, help="Path to clone_training.jsonl")
    p.add_argument("--model", default="mlx-community/Qwen3.5-2B-OptiQ-4bit", help="4-bit MLX base model")
    p.add_argument("--output-dir", type=Path, default=Path("outputs/mochi-clone-lora"))
    p.add_argument("--rank", type=int, default=8, help="Gentle LoRA rank (8 or 16)")
    p.add_argument("--max-seq-length", type=int, default=1024)
    p.add_argument("--max-steps", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--cooldown-sec", type=float, default=0.0, help="Optional thermal pause after training")
    p.add_argument("--dry-run", action="store_true", help="Validate dataset and print config without loading MLX")
    return p.parse_args()


def load_jsonl_messages(path: Path) -> list[dict]:
    if not path.exists():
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
    if not records:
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


def main() -> None:
    args = parse_args()
    records = load_jsonl_messages(args.dataset)
    sources = summarize_sources(records)
    gentle_cfg = {
        "base_model": args.model,
        "load_in_4bit": True,
        "lora_r": args.rank,
        "lora_alpha": args.rank * 2,
        "lora_dropout": 0,
        "max_seq_length": args.max_seq_length,
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "max_steps": args.max_steps,
        "use_gradient_checkpointing": "unsloth",
        "records": len(records),
        "sources": sources,
        "output_dir": str(args.output_dir),
    }

    if args.dry_run:
        print(json.dumps({"status": "dry_run_ok", "config": gentle_cfg}, indent=2))
        return

    # Lower process priority so background fine-tuning stays thermally gentle on macOS.
    if hasattr(os, "nice"):
        os.nice(10)

    from datasets import Dataset  # type: ignore[import-not-found]
    from mlx_tune import FastLanguageModel, SFTConfig, SFTTrainer  # type: ignore[import-not-found]

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.rank,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=args.rank * 2,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    texts = [
        tokenizer.apply_chat_template(rec["messages"], tokenize=False, add_generation_prompt=False)
        for rec in records
    ]
    dataset = Dataset.from_dict({"text": texts})

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=args.max_seq_length,
        args=SFTConfig(
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            warmup_steps=2,
            max_steps=args.max_steps,
            learning_rate=1e-4,
            bf16=True,
            logging_steps=5,
            output_dir=str(args.output_dir),
        ),
    )
    trainer.train()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output_dir))
    if args.cooldown_sec > 0:
        time.sleep(args.cooldown_sec)


if __name__ == "__main__":
    main()
