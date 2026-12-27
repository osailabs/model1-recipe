"""Zero-dependency OpenAI-compatible HTTP server for OSAI-Kernel-1 on Tenstorrent Blackhole P150a.

Uses only the Python standard library (`http.server.ThreadingHTTPServer`, `json`, `threading.Lock`)
so it runs out-of-the-box inside Tenstorrent's `tt-metalium` Docker image with zero extra pip
installs.

Endpoints:
  - `GET  /health`
  - `GET  /v1/models`
  - `POST /v1/completions`       (supports `prompt: str | list[str]` and `n: 1..32`, batched!)
  - `POST /v1/chat/completions`  (flattens messages cleanly onto the same batched engine)
  - `POST /admin/reload`         (hot-reloads a newly synced checkpoint without restarting Docker)

Usage (Blackhole P150a):
  python -m experiments.osai_kernel1.blackhole.serve_openai \\
      --host 0.0.0.0 --port 8000 \\
      --model-dir /models/osai-kernel1-grpo-v2 \\
      --max-seq 4096 --max-batch 8 --weight-dtype bfp8

Usage (CPU mock backend for local testing):
  python -m experiments.osai_kernel1.blackhole.serve_openai \\
      --host 127.0.0.1 --port 8000 --mock-backend
"""

from __future__ import annotations

import argparse
import hashlib
import json
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Protocol


class InferenceEngine(Protocol):
    """Shared contract matching `BlackholeOSAIKernel1Engine` in `SPEC.md` Section 4."""

    def generate_batch(
        self,
        prompts_or_ids: list[str] | list[list[int]],
        *,
        max_new_tokens: int = 1024,
        temperature: float = 0.0,
        top_p: float = 0.95,
        stop: list[str] | None = None,
    ) -> list[dict[str, Any]]: ...

    def reload(self, new_model_dir: str | Path, new_cache_dir: str | Path | None = None) -> None: ...

    def close(self) -> None: ...


_DEFAULT_MOCK_COMPLETION = (
    "<think>\n"
    "Memory-bound fused Triton kernel with masked loads/stores in FP32 and autograd backward.\n"
    "</think>\n"
    "```python\n"
    "import torch\n"
    "import triton\n"
    "import triton.language as tl\n\n"
    "@triton.jit\n"
    "def _mock_k(x_ptr, y_ptr, n, BLOCK: tl.constexpr):\n"
    "    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)\n"
    "    m = offs < n\n"
    "    tl.store(y_ptr + offs, tl.load(x_ptr + offs, mask=m, other=0.0), mask=m)\n\n"
    "def triton_op(x):\n"
    "    y = torch.empty_like(x)\n"
    "    _mock_k[(triton.cdiv(x.numel(), 256),)](x, y, x.numel(), BLOCK=256)\n"
    "    return y\n"
    "```"
)


class MockOSAIKernel1Engine:
    """Deterministic CPU mock implementing the exact `BlackholeOSAIKernel1Engine` contract."""

    def __init__(
        self,
        model_dir: str | Path = "mock://osai-kernel-1",
        cache_dir: str | Path | None = None,
        *,
        max_seq: int = 4096,
        max_batch: int = 8,
        weight_dtype: str = "bfp8",
        enable_copy_pointer: bool = True,
        enable_trace: bool = True,
        response_fn: Callable[[str, int, int, float, float], str] | None = None,
    ) -> None:
        self.model_dir = str(model_dir)
        self.cache_dir = str(cache_dir) if cache_dir is not None else None
        self.max_seq = int(max_seq)
        self.max_batch = int(max_batch)
        self.weight_dtype = str(weight_dtype)
        self.enable_copy_pointer = bool(enable_copy_pointer)
        self.enable_trace = bool(enable_trace)
        self._response_fn = response_fn
        self.reload_count = 0
        self.call_count = 0
        self.batch_sizes_seen: list[int] = []
        self.closed = False

    def _estimate_tokens(self, text: str) -> int:
        return max(1, len(text.split()))

    def _fake_ids(self, text: str, count: int) -> list[int]:
        seed = int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=4).digest(), "little")
        return [((seed + i * 31) % 200000) for i in range(count)]

    def _apply_stop(self, text: str, stop: list[str] | None) -> tuple[str, str]:
        if not stop:
            return text, "stop"
        best_pos: int | None = None
        for seq in stop:
            if not seq:
                continue
            pos = text.find(seq)
            if pos != -1 and (best_pos is None or pos < best_pos):
                best_pos = pos
        if best_pos is not None:
            return text[:best_pos], "stop"
        return text, "stop"

    def generate_batch(
        self,
        prompts_or_ids: list[str] | list[list[int]],
        *,
        max_new_tokens: int = 1024,
        temperature: float = 0.0,
        top_p: float = 0.95,
        stop: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        if self.closed:
            raise RuntimeError("MockOSAIKernel1Engine is closed")
        batch_size = len(prompts_or_ids)
        self.call_count += 1
        self.batch_sizes_seen.append(batch_size)
        if batch_size == 0:
            return []

        t0 = time.perf_counter()
        results: list[dict[str, Any]] = []
        prefill_ms = 2.5
        decode_ms = max(0.5, 0.25 * max(1, batch_size))

        for i, item in enumerate(prompts_or_ids):
            if isinstance(item, str):
                prompt_text = item
                prompt_tokens = self._estimate_tokens(prompt_text)
            else:
                prompt_text = " ".join(str(tok) for tok in item)
                prompt_tokens = len(item)

            if self._response_fn is not None:
                raw_text = self._response_fn(prompt_text, i, max_new_tokens, temperature, top_p)
            else:
                raw_text = (
                    f"# mock_call={self.call_count} slot={i} temp={temperature:.2f} "
                    f"model={Path(self.model_dir).name or self.model_dir}\n"
                    f"{_DEFAULT_MOCK_COMPLETION}"
                )

            text, finish_reason = self._apply_stop(raw_text, stop)
            # Respect max_new_tokens coarsely on whitespace tokens for realism.
            words = text.split(" ")
            if max_new_tokens > 0 and len(words) > max_new_tokens:
                text = " ".join(words[:max_new_tokens])
                finish_reason = "length"
            comp_tokens = self._estimate_tokens(text)
            token_ids = self._fake_ids(text, comp_tokens)
            elapsed_ms = max(decode_ms, (time.perf_counter() - t0) * 1000.0)
            tok_per_s = round((comp_tokens * batch_size) / (elapsed_ms / 1000.0), 2)
            results.append(
                {
                    "text": text,
                    "token_ids": token_ids,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": comp_tokens,
                    "finish_reason": finish_reason,
                    "prefill_ms": round(prefill_ms, 3),
                    "decode_ms": round(decode_ms, 3),
                    "tok_per_s": tok_per_s,
                }
            )
        return results

    def reload(self, new_model_dir: str | Path, new_cache_dir: str | Path | None = None) -> None:
        self.model_dir = str(new_model_dir)
        if new_cache_dir is not None:
            self.cache_dir = str(new_cache_dir)
        self.reload_count += 1

    def close(self) -> None:
        self.closed = True


@dataclass
class ServerState:
    """Thread-safe shared state & metrics for the OpenAI HTTP server."""

    engine: InferenceEngine
    model_name: str = "osai-kernel-1"
    backend: str = "ttnn"
    model_dir: str = ""
    cache_dir: str | None = None
    max_batch: int = 8
    max_seq: int = 4096
    weight_dtype: str = "bfp8"
    enable_trace: bool = True
    created_ts: int = field(default_factory=lambda: int(time.time()))
    lock: threading.Lock = field(default_factory=threading.Lock)
    total_requests: int = 0
    total_completion_tokens: int = 0
    recent_tok_per_s: float = 0.0
    quiet: bool = False

    def health_payload(self) -> dict[str, Any]:
        # Lock-free read so /health stays <1ms responsive even while Blackhole generates a batch.
        return {
            "status": "ok",
            "busy": self.lock.locked(),
            "model": self.model_name,
            "backend": self.backend,
            "model_dir": self.model_dir,
            "max_batch": self.max_batch,
            "max_seq": self.max_seq,
            "weight_dtype": self.weight_dtype,
            "total_requests": self.total_requests,
            "total_completion_tokens": self.total_completion_tokens,
            "recent_tok_per_s": round(self.recent_tok_per_s, 2),
        }

    def models_payload(self) -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": self.model_name,
                    "object": "model",
                    "created": self.created_ts,
                    "owned_by": "osai-labs",
                }
            ],
        }

    def run_batched(
        self,
        prompts: list[str],
        *,
        n: int,
        max_tokens: int,
        temperature: float,
        top_p: float,
        stop: list[str] | None,
    ) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, float]]:
        """Expand `(prompts, n)` and dispatch chunks of up to `max_batch` under one device lock."""
        flat_prompts: list[str] = []
        for prompt in prompts:
            for _ in range(n):
                flat_prompts.append(prompt)

        chunk_size = max(1, self.max_batch)
        outputs: list[dict[str, Any]] = []
        total_prefill_ms = 0.0
        total_decode_ms = 0.0
        sum_item_tps = 0.0

        with self.lock:
            for start in range(0, len(flat_prompts), chunk_size):
                chunk = flat_prompts[start : start + chunk_size]
                chunk_out = self.engine.generate_batch(
                    chunk,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    stop=stop,
                )
                if len(chunk_out) != len(chunk):
                    raise RuntimeError(
                        f"Engine returned {len(chunk_out)} completions for chunk of size {len(chunk)}"
                    )
                outputs.extend(chunk_out)
                if chunk_out:
                    total_prefill_ms += max(float(item.get("prefill_ms", 0.0)) for item in chunk_out)
                    total_decode_ms += max(float(item.get("decode_ms", 0.0)) for item in chunk_out)
                    sum_item_tps += max(float(item.get("tok_per_s", 0.0)) for item in chunk_out)

            prompt_tokens = sum(int(item.get("prompt_tokens", 0)) for item in outputs)
            completion_tokens = sum(int(item.get("completion_tokens", 0)) for item in outputs)
            if total_decode_ms > 0.0:
                tok_per_s = completion_tokens / (total_decode_ms / 1000.0)
            else:
                n_chunks = max(1, (len(flat_prompts) + chunk_size - 1) // chunk_size)
                tok_per_s = sum_item_tps / n_chunks

            self.total_requests += 1
            self.total_completion_tokens += completion_tokens
            self.recent_tok_per_s = tok_per_s

        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        timings = {
            "prefill_ms": round(total_prefill_ms, 3),
            "decode_ms": round(total_decode_ms, 3),
            "tok_per_s": round(tok_per_s, 2),
        }
        return outputs, usage, timings

    def reload_model(self, new_model_dir: str, new_cache_dir: str | None = None) -> dict[str, Any]:
        with self.lock:
            self.engine.reload(new_model_dir, new_cache_dir)
            self.model_dir = new_model_dir
            if new_cache_dir is not None:
                self.cache_dir = new_cache_dir
            return {
                "status": "ok",
                "model": self.model_name,
                "backend": self.backend,
                "model_dir": self.model_dir,
                "cache_dir": self.cache_dir,
            }


def _normalize_stop(raw_stop: Any) -> list[str] | None:
    if raw_stop is None:
        return None
    if isinstance(raw_stop, str):
        return [raw_stop] if raw_stop else None
    if isinstance(raw_stop, list) and all(isinstance(x, str) for x in raw_stop):
        filtered = [x for x in raw_stop if x]
        return filtered or None
    raise ValueError("'stop' must be a string, list of strings, or null")


def _extract_generation_params(payload: dict[str, Any]) -> tuple[int, int, float, float, list[str] | None]:
    raw_n = payload.get("n", 1)
    if isinstance(raw_n, bool) or not isinstance(raw_n, int) or not (1 <= raw_n <= 32):
        raise ValueError("'n' must be an integer between 1 and 32")

    raw_max_tokens = payload.get("max_tokens", 1024)
    if isinstance(raw_max_tokens, bool) or not isinstance(raw_max_tokens, int) or raw_max_tokens < 1:
        raise ValueError("'max_tokens' must be a positive integer")

    raw_temp = payload.get("temperature", 0.0)
    if isinstance(raw_temp, bool) or not isinstance(raw_temp, (int, float)) or raw_temp < 0.0:
        raise ValueError("'temperature' must be a non-negative number")

    raw_top_p = payload.get("top_p", 0.95)
    if isinstance(raw_top_p, bool) or not isinstance(raw_top_p, (int, float)) or not (0.0 < raw_top_p <= 1.0):
        raise ValueError("'top_p' must be a number in (0, 1]")

    stop = _normalize_stop(payload.get("stop"))
    return raw_n, raw_max_tokens, float(raw_temp), float(raw_top_p), stop


def _flatten_chat_messages(messages: list[Any]) -> str:
    """Flatten OpenAI chat messages cleanly into a single prompt string."""
    parts: list[str] = []
    last_role = ""
    for msg in messages:
        if not isinstance(msg, dict):
            raise ValueError("Each item in 'messages' must be an object")
        role = str(msg.get("role", "user")).strip().lower()
        content = msg.get("content", "")
        if isinstance(content, list):
            chunks: list[str] = []
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    chunks.append(str(block.get("text", "")))
                elif isinstance(block, str):
                    chunks.append(block)
            text = "\n".join(chunks)
        else:
            text = str(content)
        label = {
            "system": "System",
            "user": "User",
            "assistant": "Assistant",
            "tool": "Tool",
        }.get(role, role.capitalize() or "User")
        parts.append(f"{label}: {text}" if text else f"{label}:")
        last_role = role
    if last_role != "assistant":
        parts.append("Assistant:")
    return "\n\n".join(parts)


def _make_handler(state: ServerState) -> type[BaseHTTPRequestHandler]:
    class OpenAIRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            if not state.quiet:
                super().log_message(format, *args)

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _send_error_json(self, status: int, message: str, err_type: str = "invalid_request_error") -> None:
            self._send_json(status, {"error": {"message": message, "type": err_type}})

        def _read_json_body(self) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                raise ValueError("Missing Content-Length header")
            try:
                length = int(raw_len)
            except ValueError as exc:
                raise ValueError(f"Invalid Content-Length: {raw_len!r}") from exc
            if length < 0:
                raise ValueError("Content-Length must be non-negative")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                data = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid JSON body: {exc}") from exc
            if not isinstance(data, dict):
                raise ValueError("JSON request body must be an object")
            return data

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send_json(HTTPStatus.OK, state.health_payload())
                return
            if path == "/v1/models":
                self._send_json(HTTPStatus.OK, state.models_payload())
                return
            self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown endpoint: {path}", "not_found_error")

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            try:
                payload = self._read_json_body()
            except ValueError as exc:
                self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
                return

            if path == "/v1/completions":
                self._handle_completions(payload)
                return
            if path == "/v1/chat/completions":
                self._handle_chat_completions(payload)
                return
            if path == "/admin/reload":
                self._handle_reload(payload)
                return
            self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown endpoint: {path}", "not_found_error")

        def _handle_completions(self, payload: dict[str, Any]) -> None:
            raw_prompt = payload.get("prompt")
            if isinstance(raw_prompt, str):
                prompts = [raw_prompt]
            elif isinstance(raw_prompt, list) and raw_prompt and all(isinstance(p, str) for p in raw_prompt):
                prompts = list(raw_prompt)
            else:
                self._send_error_json(HTTPStatus.BAD_REQUEST, "'prompt' must be a string or non-empty list of strings")
                return

            try:
                n, max_tokens, temperature, top_p, stop = _extract_generation_params(payload)
            except ValueError as exc:
                self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
                return

            try:
                outputs, usage, timings = state.run_batched(
                    prompts,
                    n=n,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    stop=stop,
                )
            except Exception as exc:
                self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc), "server_error")
                return

            choices = [
                {
                    "text": str(item.get("text", "")),
                    "index": idx,
                    "logprobs": None,
                    "finish_reason": str(item.get("finish_reason", "stop")),
                }
                for idx, item in enumerate(outputs)
            ]
            resp = {
                "id": f"cmpl-{uuid.uuid4().hex}",
                "object": "text_completion",
                "created": int(time.time()),
                "model": str(payload.get("model") or state.model_name),
                "choices": choices,
                "usage": usage,
                "timings": timings,
            }
            self._send_json(HTTPStatus.OK, resp)

        def _handle_chat_completions(self, payload: dict[str, Any]) -> None:
            messages = payload.get("messages")
            if not isinstance(messages, list) or not messages:
                self._send_error_json(HTTPStatus.BAD_REQUEST, "'messages' must be a non-empty list")
                return

            try:
                prompt = _flatten_chat_messages(messages)
                n, max_tokens, temperature, top_p, stop = _extract_generation_params(payload)
            except ValueError as exc:
                self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
                return

            try:
                outputs, usage, timings = state.run_batched(
                    [prompt],
                    n=n,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    stop=stop,
                )
            except Exception as exc:
                self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc), "server_error")
                return

            choices = [
                {
                    "index": idx,
                    "message": {
                        "role": "assistant",
                        "content": str(item.get("text", "")),
                    },
                    "finish_reason": str(item.get("finish_reason", "stop")),
                }
                for idx, item in enumerate(outputs)
            ]
            resp = {
                "id": f"chatcmpl-{uuid.uuid4().hex}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": str(payload.get("model") or state.model_name),
                "choices": choices,
                "usage": usage,
                "timings": timings,
            }
            self._send_json(HTTPStatus.OK, resp)

        def _handle_reload(self, payload: dict[str, Any]) -> None:
            model_dir = payload.get("model_dir")
            if not isinstance(model_dir, str) or not model_dir.strip():
                self._send_error_json(HTTPStatus.BAD_REQUEST, "'model_dir' must be a non-empty string")
                return
            cache_dir = payload.get("cache_dir")
            if cache_dir is not None and not isinstance(cache_dir, str):
                self._send_error_json(HTTPStatus.BAD_REQUEST, "'cache_dir' must be a string or null")
                return
            try:
                result = state.reload_model(model_dir.strip(), cache_dir.strip() if cache_dir else None)
            except Exception as exc:
                self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc), "server_error")
                return
            self._send_json(HTTPStatus.OK, result)

    return OpenAIRequestHandler


class OSAIKernel1HTTPServer(ThreadingHTTPServer):
    """`ThreadingHTTPServer` carrying typed `ServerState`."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], state: ServerState) -> None:
        self.state = state
        super().__init__(server_address, _make_handler(state))


def _load_ttnn_engine(
    *,
    model_dir: str,
    cache_dir: str | None,
    max_seq: int,
    max_batch: int,
    weight_dtype: str,
    enable_trace: bool,
) -> InferenceEngine:
    # Lazy import so CPU/mock deployments never import `ttnn` or `ttnn_engine`.
    from experiments.osai_kernel1.blackhole.ttnn_engine import BlackholeOSAIKernel1Engine

    return BlackholeOSAIKernel1Engine(
        model_dir=model_dir,
        cache_dir=cache_dir,
        max_seq=max_seq,
        max_batch=max_batch,
        weight_dtype=weight_dtype,
        enable_trace=enable_trace,
    )


def create_server(
    *,
    host: str = "0.0.0.0",
    port: int = 8000,
    model_dir: str = "",
    cache_dir: str | None = None,
    max_seq: int = 4096,
    max_batch: int = 8,
    weight_dtype: str = "bfp8",
    enable_trace: bool = True,
    mock_backend: bool = False,
    model_name: str = "osai-kernel-1",
    engine: InferenceEngine | None = None,
    quiet: bool = False,
) -> OSAIKernel1HTTPServer:
    """Build a ready-to-serve `OSAIKernel1HTTPServer` (supports port `0` for tests)."""
    if engine is not None:
        active_engine = engine
        backend = "mock" if isinstance(engine, MockOSAIKernel1Engine) else "custom"
    elif mock_backend:
        active_engine = MockOSAIKernel1Engine(
            model_dir=model_dir or "mock://osai-kernel-1",
            cache_dir=cache_dir,
            max_seq=max_seq,
            max_batch=max_batch,
            weight_dtype=weight_dtype,
            enable_trace=enable_trace,
        )
        backend = "mock"
    else:
        if not model_dir:
            raise ValueError("--model-dir is required unless --mock-backend is set")
        active_engine = _load_ttnn_engine(
            model_dir=model_dir,
            cache_dir=cache_dir,
            max_seq=max_seq,
            max_batch=max_batch,
            weight_dtype=weight_dtype,
            enable_trace=enable_trace,
        )
        backend = "ttnn"

    state = ServerState(
        engine=active_engine,
        model_name=model_name,
        backend=backend,
        model_dir=model_dir or ("mock://osai-kernel-1" if mock_backend else ""),
        cache_dir=cache_dir,
        max_batch=max(1, int(max_batch)),
        max_seq=int(max_seq),
        weight_dtype=weight_dtype,
        enable_trace=bool(enable_trace),
        quiet=quiet,
    )
    return OSAIKernel1HTTPServer((host, port), state)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Zero-dependency OpenAI-compatible HTTP server for OSAI-Kernel-1 on Blackhole P150a"
    )
    ap.add_argument("--host", type=str, default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model-dir", type=str, default="")
    ap.add_argument("--cache-dir", type=str, default=None)
    ap.add_argument("--max-seq", type=int, default=4096)
    ap.add_argument("--max-batch", type=int, default=8)
    ap.add_argument("--weight-dtype", choices=("bfp8", "bfp4"), default="bfp8")
    ap.add_argument("--no-trace", action="store_true")
    ap.add_argument("--mock-backend", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    server = create_server(
        host=args.host,
        port=args.port,
        model_dir=args.model_dir,
        cache_dir=args.cache_dir,
        max_seq=args.max_seq,
        max_batch=args.max_batch,
        weight_dtype=args.weight_dtype,
        enable_trace=not args.no_trace,
        mock_backend=args.mock_backend,
    )
    bound_host, bound_port = server.server_address[:2]
    print(
        f"OSAI-Kernel-1 OpenAI server listening on http://{bound_host}:{bound_port} "
        f"(backend={server.state.backend}, model={server.state.model_name}, "
        f"max_batch={server.state.max_batch}, max_seq={server.state.max_seq}, "
        f"weight_dtype={server.state.weight_dtype})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        server.state.engine.close()


if __name__ == "__main__":
    main()
