"""In-process deterministic FastAPI OpenAI-compatible SSE server for load testing.

Simulates memory-bandwidth-bound decode, prefill cost, finite concurrency queueing,
and exposes an ``agent-serve``-compatible ``GET /stats`` endpoint.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from llm_bench.physics import (
    BYTES_PER_GB,
    get_reference_model,
    kv_bytes_per_token,
    min_tpot_ms,
    total_kv_bytes,
    weight_bytes,
)


class _Message(BaseModel):
    model_config = ConfigDict(extra="ignore")
    role: str
    content: str


class _ChatCompletionPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")
    model: str = "fake-qwen2.5-3b"
    messages: list[_Message] = Field(default_factory=list)
    max_tokens: int = Field(default=16, ge=1, le=2048)
    temperature: float = 0.0
    stream: bool = True


@dataclass(frozen=True)
class FakeServerConfig:
    """Physics and queueing configuration for the simulated ASGI server."""

    model_name: str = "qwen2.5-3b"
    weight_bits: float = 4.0
    kv_bits: float = 16.0
    kv_quant_mode: str = "fp16"
    bandwidth_gbps: float = 100.0
    bw_efficiency: float = 0.72
    prefill_tok_s: float = 1200.0
    max_concurrency: int = 2
    batch_contention_factor: float = 0.18
    time_scale: float = 1.0
    total_blocks: int = 64
    block_tokens: int = 16
    queue_limit: int = 256
    fail_over_limit: bool = False


@dataclass
class _ServerState:
    config: FakeServerConfig
    semaphore: asyncio.Semaphore = field(init=False)
    passes: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    decoded: int = 0
    waiting: int = 0
    running: int = 0
    requests_completed: int = 0
    requests_rejected: int = 0
    peak_waiting: int = 0
    peak_running: int = 0
    last_queue_wait_ms: float = 0.0

    def __post_init__(self) -> None:
        self.semaphore = asyncio.Semaphore(self.config.max_concurrency)

    def bytes_per_block(self) -> int:
        arch = get_reference_model(self.config.model_name)
        bpt = kv_bytes_per_token(
            arch.num_layers,
            arch.num_kv_heads,
            arch.head_dim,
            self.config.kv_bits,
        )
        return round(bpt * self.config.block_tokens)

    def blocks_snapshot(self) -> dict[str, int]:
        used = min(self.config.total_blocks, self.running * 2)
        idle = min(self.config.total_blocks - used, self.waiting)
        free = max(0, self.config.total_blocks - used - idle)
        return {"in_use": used, "idle": idle, "free": free}


def _estimate_step_sleep_s(cfg: FakeServerConfig, prompt_tokens: int, active: int) -> float:
    arch = get_reference_model(cfg.model_name)
    w_bytes = weight_bytes(arch.params_m, cfg.weight_bits)
    kv_bpt = kv_bytes_per_token(arch.num_layers, arch.num_kv_heads, arch.head_dim, cfg.kv_bits)
    kv_bytes = total_kv_bytes(kv_bpt, max(1, prompt_tokens), batch_size=max(1, active))
    effective_bw = cfg.bandwidth_gbps * cfg.bw_efficiency
    base_ms = min_tpot_ms(w_bytes, kv_bytes, effective_bw)
    contention = 1.0 + cfg.batch_contention_factor * max(0, active - 1)
    return (base_ms * contention / 1000.0) * cfg.time_scale


def _estimate_prefill_sleep_s(cfg: FakeServerConfig, prompt_tokens: int, active: int) -> float:
    effective_prefill = cfg.prefill_tok_s / (1.0 + 0.12 * max(0, active - 1))
    return (max(1, prompt_tokens) / max(1.0, effective_prefill)) * cfg.time_scale


def create_fake_app(config: FakeServerConfig | None = None) -> FastAPI:
    """Create an in-process FastAPI OpenAI-compatible SSE server."""
    cfg = config or FakeServerConfig()
    # Validate model exists and bandwidth is sane up front.
    _ = get_reference_model(cfg.model_name)
    if cfg.bandwidth_gbps <= 0 or cfg.bw_efficiency <= 0:
        raise ValueError("bandwidth_gbps and bw_efficiency must be positive")
    if cfg.max_concurrency <= 0 or cfg.time_scale <= 0:
        raise ValueError("max_concurrency and time_scale must be positive")

    state = _ServerState(config=cfg)
    app = FastAPI(title="llm-bench-fake-server")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "model": cfg.model_name, "mode": "simulated"}

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {"object": "list", "data": [{"id": cfg.model_name, "object": "model"}]}

    @app.get("/stats")
    async def stats() -> dict[str, Any]:
        blocks = state.blocks_snapshot()
        return {
            "passes": state.passes,
            "prompt_tokens": state.prompt_tokens,
            "prompt_tokens_total": state.prompt_tokens,
            "cached_tokens": state.cached_tokens,
            "prompt_computed": state.prompt_tokens - state.cached_tokens,
            "recomputed": 0,
            "decoded": state.decoded,
            "decode_tokens_total": state.decoded,
            "preemptions": 0,
            "holds": 0,
            "holds_used": 0,
            "holds_expired": 0,
            "holds_broken": 0,
            "waiting": state.waiting,
            "running": state.running,
            "blocks": blocks,
            "bytes_per_block": state.bytes_per_block(),
            "kv_quant_mode": cfg.kv_quant_mode,
            "requests_completed": state.requests_completed,
            "requests_rejected": state.requests_rejected,
            "peak_waiting": state.peak_waiting,
            "peak_running": state.peak_running,
            "effective_bw_gbps": (cfg.bandwidth_gbps * cfg.bw_efficiency * BYTES_PER_GB)
            / BYTES_PER_GB,
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(payload: _ChatCompletionPayload) -> StreamingResponse:
        if cfg.fail_over_limit and state.waiting >= cfg.queue_limit:
            state.requests_rejected += 1
            raise HTTPException(status_code=429, detail="Queue limit reached")

        prompt_text = " ".join(m.content for m in payload.messages)
        prompt_tokens = max(8, len(prompt_text.split()))
        n_tokens = payload.max_tokens

        async def event_stream() -> AsyncIterator[bytes]:
            arrived = time.perf_counter()
            state.waiting += 1
            state.peak_waiting = max(state.peak_waiting, state.waiting)
            acquired = False
            try:
                await state.semaphore.acquire()
                acquired = True
                state.waiting -= 1
                state.running += 1
                state.peak_running = max(state.peak_running, state.running)
                queue_wait_ms = (time.perf_counter() - arrived) * 1000.0
                state.last_queue_wait_ms = queue_wait_ms

                prefill_s = _estimate_prefill_sleep_s(cfg, prompt_tokens, state.running)
                await asyncio.sleep(prefill_s)
                state.prompt_tokens += prompt_tokens

                for idx in range(n_tokens):
                    step_s = _estimate_step_sleep_s(
                        cfg,
                        prompt_tokens + idx,
                        state.running,
                    )
                    await asyncio.sleep(step_s)
                    state.passes += 1
                    state.decoded += 1
                    is_last = idx == n_tokens - 1
                    chunk: dict[str, Any] = {
                        "id": f"chatcmpl-sim-{state.requests_completed}-{idx}",
                        "object": "chat.completion.chunk",
                        "model": payload.model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": f"t{idx} "},
                                "finish_reason": "stop" if is_last else None,
                            }
                        ],
                        "timings": {"queue_wait_ms": round(queue_wait_ms, 4)},
                    }
                    if is_last:
                        chunk["usage"] = {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": n_tokens,
                            "total_tokens": prompt_tokens + n_tokens,
                        }
                    yield f"data: {json.dumps(chunk)}\n\n".encode()

                state.requests_completed += 1
                yield b"data: [DONE]\n\n"
            finally:
                if acquired:
                    state.running -= 1
                    state.semaphore.release()
                else:
                    state.waiting -= 1

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    return app


class _QueueByteStream(httpx.AsyncByteStream):
    """Yields ASGI response body chunks incrementally as they are produced."""

    def __init__(self, queue: asyncio.Queue[bytes | None], task: asyncio.Task[None]) -> None:
        self._queue = queue
        self._task = task

    async def __aiter__(self) -> AsyncIterator[bytes]:
        while True:
            chunk = await self._queue.get()
            if chunk is None:
                break
            yield chunk
        await self._task

    async def aclose(self) -> None:
        if not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                return


class StreamingASGITransport(httpx.AsyncBaseTransport):
    """In-process ASGI transport that streams SSE chunks incrementally.

    Unlike ``httpx.ASGITransport`` (which buffers the full body before returning),
    this transport pushes each ``http.response.body`` chunk through an
    ``asyncio.Queue`` so client-side TTFT and TPOT measure real token timing.
    """

    def __init__(self, app: Any, client: tuple[str, int] = ("127.0.0.1", 0)) -> None:
        self.app = app
        self.client = client

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        body_bytes = await request.aread()
        scope: dict[str, Any] = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": request.method,
            "headers": [(k.lower(), v) for (k, v) in request.headers.raw],
            "scheme": request.url.scheme,
            "path": request.url.path,
            "raw_path": request.url.raw_path.split(b"?")[0],
            "query_string": request.url.query,
            "server": (request.url.host, request.url.port or 80),
            "client": self.client,
            "root_path": "",
        }

        request_sent = False
        response_done = asyncio.Event()
        started = asyncio.Event()
        status_code = 500
        response_headers: list[tuple[bytes, bytes]] = []
        chunk_queue: asyncio.Queue[bytes | None] = asyncio.Queue()

        async def receive() -> dict[str, Any]:
            nonlocal request_sent
            if not request_sent:
                request_sent = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            await response_done.wait()
            return {"type": "http.disconnect"}

        async def send(message: dict[str, Any]) -> None:
            nonlocal status_code, response_headers
            msg_type = message["type"]
            if msg_type == "http.response.start":
                status_code = int(message["status"])
                response_headers = list(message.get("headers", []))
                started.set()
            elif msg_type == "http.response.body":
                chunk = message.get("body", b"")
                if chunk and request.method != "HEAD":
                    await chunk_queue.put(bytes(chunk))
                if not message.get("more_body", False):
                    response_done.set()
                    await chunk_queue.put(None)

        async def _runner() -> None:
            try:
                await self.app(scope, receive, send)
            finally:
                if not started.is_set():
                    started.set()
                if not response_done.is_set():
                    response_done.set()
                    await chunk_queue.put(None)

        task = asyncio.create_task(_runner())
        await started.wait()
        return httpx.Response(
            status_code=status_code,
            headers=response_headers,
            stream=_QueueByteStream(chunk_queue, task),
        )
