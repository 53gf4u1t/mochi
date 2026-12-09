"""Launcher for `optiq serve` (mlx-optiq) with hot-swappable LoRA adapters."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Serve Mochi's local Clone via optiq serve.")
    p.add_argument("--model", default="mlx-community/Qwen2.5-3B-Instruct-4bit")
    p.add_argument("--adapter", action="append", default=[], help="LoRA adapter path (repeatable for hot-swap)")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--check", action="store_true", help="Check if `optiq` binary is installed")
    p.add_argument("--dry-run", action="store_true", help="Print the exact optiq serve command and exit")
    return p.parse_args()


def build_command(args: argparse.Namespace) -> list[str]:
    cmd = ["optiq", "serve", "--model", args.model, "--host", args.host, "--port", str(args.port)]
    for adapter in args.adapter:
        cmd.extend(["--adapter", adapter])
    return cmd


def main() -> int:
    args = parse_args()
    cmd = build_command(args)
    optiq_bin = shutil.which("optiq")

    if args.check or args.dry_run:
        print(json.dumps({"optiq_found": optiq_bin is not None, "optiq_path": optiq_bin, "command": cmd}, indent=2))
        return 0 if (args.dry_run or optiq_bin is not None) else 1

    if optiq_bin is None:
        print("Error: `optiq` CLI not found. Run `cd clone && uv sync --extra mlx` first.", file=sys.stderr)
        return 1

    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
