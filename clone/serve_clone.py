"""Cross-platform local Clone server (Apple Silicon MLX `optiq`, `llama-server` for CUDA/Vulkan/ROCm/CPU,
or CUDA PyTorch+PEFT when serving a freshly trained safetensors LoRA) with managed daemon lifecycle."""

from __future__ import annotations

import argparse
import http.server
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

DEFAULT_MLX_MODEL = "mlx-community/Qwen3.5-2B-OptiQ-4bit"
DEFAULT_GGUF_MODEL = "unsloth/Qwen3.5-2B-GGUF:Q4_K_M"
DEFAULT_HF_MODEL = "Qwen/Qwen3.5-2B"


def detect_backend(requested: str = "auto") -> str:
    req = (requested or "auto").strip().lower()
    if req in ("mlx", "cuda", "llamacpp"):
        return req
    if platform.system() == "Darwin" and platform.machine().lower() in ("arm64", "aarch64"):
        return "mlx"
    if shutil.which("nvidia-smi") is not None:
        return "cuda"
    return "llamacpp"


def has_peft_safetensors_adapter(adapters: list[str]) -> bool:
    return any((Path(a) / "adapter_config.json").is_file() for a in adapters)


def resolve_model_for_backend(model: str | None, backend: str, use_peft_server: bool = False) -> str:
    raw = (model or "").strip()
    if backend == "mlx":
        return raw or DEFAULT_MLX_MODEL
    if use_peft_server:
        if not raw or raw.startswith("mlx-community/"):
            return DEFAULT_HF_MODEL
        return raw
    if not raw or raw.startswith("mlx-community/"):
        return DEFAULT_GGUF_MODEL
    return raw


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Serve Mochi's local Clone via MLX optiq, llama-server, or CUDA PEFT.")
    p.add_argument("--backend", default="auto", choices=["auto", "mlx", "cuda", "llamacpp"])
    p.add_argument("--model", default="")
    p.add_argument("--adapter", action="append", default=[], help="LoRA adapter path (repeatable)")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--pid-file", type=Path, default=None, help="PID file for managed daemon lifecycle")
    p.add_argument("--daemon", action="store_true", help="Launch detached background Clone server")
    p.add_argument("--stop", action="store_true", help="Stop managed background Clone server")
    p.add_argument("--status", action="store_true", help="Print JSON status of managed Clone server")
    p.add_argument("--check", action="store_true", help="Check runtime binary availability")
    p.add_argument("--dry-run", action="store_true", help="Print resolved backend & command and exit")
    return p.parse_args()


def build_command(args: argparse.Namespace, backend: str) -> tuple[list[str], str]:
    use_peft = backend == "cuda" and has_peft_safetensors_adapter(args.adapter)
    model = resolve_model_for_backend(args.model, backend, use_peft_server=use_peft)
    if backend == "mlx":
        cmd = ["optiq", "serve", "--model", model, "--host", args.host, "--port", str(args.port)]
        for adapter in args.adapter:
            cmd.extend(["--adapter", adapter])
        return cmd, model
    if use_peft:
        cmd = [sys.executable, str(Path(__file__).resolve()), "--backend", "cuda", "--model", model, "--host", args.host, "--port", str(args.port)]
        for adapter in args.adapter:
            cmd.extend(["--adapter", adapter])
        return cmd, model
    cmd = ["llama-server", "--host", args.host, "--port", str(args.port)]
    if Path(model).exists():
        cmd.extend(["-m", model])
    else:
        cmd.extend(["-hf", model])
    if backend == "cuda":
        cmd.extend(["-ngl", "99"])
    for adapter in args.adapter:
        cmd.extend(["--lora", adapter])
    return cmd, model


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def read_pid_record(pid_file: Path | None) -> tuple[int | None, str | None]:
    if not pid_file or not pid_file.is_file():
        return None, None
    try:
        raw = pid_file.read_text(encoding="utf-8").strip()
        if raw.startswith("{"):
            obj = json.loads(raw)
            return int(obj.get("pid")), str(obj.get("binary") or "")
        return int(raw), None
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None, None


def pid_matches_clone(pid: int, expected_bin: str | None) -> bool:
    if not pid_alive(pid):
        return False
    if not expected_bin:
        return True
    try:
        out = subprocess.check_output(["ps", "-p", str(pid), "-o", "args="], stderr=subprocess.DEVNULL, text=True).strip()
        base = Path(expected_bin).name
        return base in out or "serve_clone.py" in out or "optiq" in out or "llama-server" in out
    except Exception:
        return True


def endpoint_healthy(host: str, port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/v1/models", timeout=1.0) as r:
            return r.status == 200
    except Exception:
        return False


def run_cuda_peft_server(model_id: str, adapters: list[str], host: str, port: int) -> int:
    import torch  # type: ignore[import-not-found]
    from peft import PeftModel  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # type: ignore[import-not-found]

    if not torch.cuda.is_available():
        print("Error: CUDA PEFT server requires an NVIDIA CUDA GPU. Use `llama-server` for CPU/Vulkan/ROCm.", file=sys.stderr)
        return 1
    tok = AutoTokenizer.from_pretrained(model_id)
    qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    base = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=qcfg, device_map="auto")
    adapter_dir = next((a for a in reversed(adapters) if (Path(a) / "adapter_config.json").is_file()), None)
    model = PeftModel.from_pretrained(base, adapter_dir) if adapter_dir else base
    model.eval()
    infer_lock = threading.Lock()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, _fmt: str, *_a: object) -> None:
            pass

        def _send(self, code: int, obj: dict) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/v1/models":
                self._send(200, {"object": "list", "data": [{"id": model_id, "object": "model"}]})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/v1/chat/completions":
                self._send(404, {"error": "not found"})
                return
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8") or "{}")
            msgs = body.get("messages") or []
            max_new = int(body.get("max_tokens") or 256)
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) if hasattr(tok, "apply_chat_template") else "\n".join(m.get("content", "") for m in msgs)
            with infer_lock:
                ids = tok(prompt, return_tensors="pt").to("cuda")
                with torch.no_grad():
                    out = model.generate(**ids, max_new_tokens=max_new, do_sample=False)
                gen = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
            self._send(200, {"id": "mochi-clone", "object": "chat.completion", "model": model_id, "choices": [{"index": 0, "message": {"role": "assistant", "content": gen}, "finish_reason": "stop"}]})

    srv = http.server.ThreadingHTTPServer((host, port), Handler)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


def main() -> int:
    args = parse_args()
    backend = detect_backend(args.backend)
    cmd, model = build_command(args, backend)

    if args.status:
        pid, expected_bin = read_pid_record(args.pid_file)
        alive = pid is not None and pid_matches_clone(pid, expected_bin)
        running = alive or endpoint_healthy(args.host, args.port)
        print(json.dumps({"running": running, "pid": pid if alive else None, "backend": backend, "model": model, "url": f"http://{args.host}:{args.port}/v1/chat/completions"}, indent=2))
        return 0

    if args.stop:
        pid, expected_bin = read_pid_record(args.pid_file)
        stopped = False
        if pid and pid_matches_clone(pid, expected_bin):
            try:
                os.kill(pid, signal.SIGTERM)
                stopped = True
            except OSError:
                pass
        if args.pid_file and args.pid_file.exists():
            args.pid_file.unlink(missing_ok=True)
        print(json.dumps({"stopped": stopped, "pid": pid}, indent=2))
        return 0

    binary = cmd[0]
    bin_path = shutil.which(binary) if not Path(binary).is_absolute() else binary
    if args.check or args.dry_run:
        print(json.dumps({"backend": backend, "model": model, "binary_found": bin_path is not None, "binary_path": bin_path, "command": cmd}, indent=2))
        return 0 if (args.dry_run or bin_path is not None) else 1

    if args.daemon:
        if endpoint_healthy(args.host, args.port):
            print(json.dumps({"status": "already_running", "backend": backend, "url": f"http://{args.host}:{args.port}/v1/chat/completions"}))
            return 0
        if bin_path is None:
            print(f"Error: `{binary}` not found for backend '{backend}'. Install `llama-server` (llama.cpp) or run `mochi setup`.", file=sys.stderr)
            return 1
        log_path = (args.pid_file.with_suffix(".log") if args.pid_file else Path.cwd() / "clone_server.log")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_fh = log_path.open("ab")
        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log_fh, stderr=log_fh, start_new_session=True)
        finally:
            log_fh.close()
        if args.pid_file:
            args.pid_file.parent.mkdir(parents=True, exist_ok=True)
            args.pid_file.write_text(json.dumps({"pid": proc.pid, "binary": binary}), encoding="utf-8")
        healthy = False
        for _ in range(60):
            if endpoint_healthy(args.host, args.port):
                healthy = True
                break
            if proc.poll() is not None:
                if args.pid_file:
                    args.pid_file.unlink(missing_ok=True)
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-600:] if log_path.is_file() else ""
                print(f"Error: clone server exited early ({proc.returncode}). Log:\n{tail}", file=sys.stderr)
                return proc.returncode or 1
            time.sleep(0.5)
        if not healthy:
            try:
                proc.terminate()
            except OSError:
                pass
            if args.pid_file:
                args.pid_file.unlink(missing_ok=True)
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-600:] if log_path.is_file() else ""
            print(f"Error: clone server failed health check on http://{args.host}:{args.port}/v1/models after 30s. Log:\n{tail}", file=sys.stderr)
            return 1
        print(json.dumps({"status": "started", "pid": proc.pid, "backend": backend, "log": str(log_path), "url": f"http://{args.host}:{args.port}/v1/chat/completions"}))
        return 0

    if cmd[0] == sys.executable and len(cmd) > 1 and Path(cmd[1]).resolve() == Path(__file__).resolve():
        return run_cuda_peft_server(model, args.adapter, args.host, args.port)

    if bin_path is None:
        print(f"Error: `{binary}` not found for backend '{backend}'. Install `llama-server` (llama.cpp) or run `mochi setup`.", file=sys.stderr)
        return 1
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
