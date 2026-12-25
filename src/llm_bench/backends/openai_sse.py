"""OpenAI-compatible SSE chunk parser and async streaming client.

Compatible with Ollama, llama-server, mlx_lm.server, agent-serve, and vLLM.
"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Protocol

import httpx


@dataclass(frozen=True)
class ChatRequest:
    """Minimal OpenAI ``/v1/chat/completions`` streaming request payload."""

    model: str
    prompt: str
    max_tokens: int = 32
    temperature: float = 0.0
    stream: bool = True

    def to_payload(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "messages": [{"role": "user", "content": self.prompt}],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "stream": self.stream,
        }


@dataclass(frozen=True)
class SSEChunk:
    """Parsed content extracted from a single OpenAI SSE ``data:`` frame."""

    text: str
    done: bool
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    queue_wait_ms: float | None = None


@dataclass(frozen=True)
class StreamOutcome:
    """Client-side latency breakdown for one streaming completion request."""

    ok: bool
    ttft_ms: float | None
    e2e_ms: float
    token_timestamps_ms: tuple[float, ...]
    prompt_tokens: int
    completion_tokens: int
    text: str
    queue_wait_ms: float | None = None
    error: str | None = None

    @property
    def tpot_ms(self) -> float | None:
        """Mean inter-token latency (ms) between first and final content token."""
        if len(self.token_timestamps_ms) < 2:
            return None
        span = self.token_timestamps_ms[-1] - self.token_timestamps_ms[0]
        return span / (len(self.token_timestamps_ms) - 1)


class SSEClientProtocol(Protocol):
    """Interface for streaming chat completions during load generation."""

    async def stream(
        self,
        client: httpx.AsyncClient,
        request: ChatRequest,
        *,
        endpoint: str = "/v1/chat/completions",
    ) -> StreamOutcome: ...


def parse_sse_chunk(raw_data: str) -> SSEChunk | None:
    """Parse the payload portion after ``data:`` from an OpenAI SSE line.

    Returns ``None`` for empty lines or non-JSON heartbeats.
    """
    payload = raw_data.strip()
    if not payload:
        return None
    if payload == "[DONE]":
        return SSEChunk(text="", done=True)

    obj = json.loads(payload)
    if not isinstance(obj, dict):
        return None

    choices = obj.get("choices") or []
    text = ""
    finish_reason: str | None = None
    if choices and isinstance(choices[0], dict):
        choice0 = choices[0]
        finish_reason = choice0.get("finish_reason")
        delta = choice0.get("delta")
        if isinstance(delta, dict):
            content = delta.get("content")
            if isinstance(content, str):
                text = content
        elif isinstance(choice0.get("text"), str):
            text = choice0["text"]

    usage = obj.get("usage")
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    if isinstance(usage, dict):
        if isinstance(usage.get("prompt_tokens"), int):
            prompt_tokens = usage["prompt_tokens"]
        if isinstance(usage.get("completion_tokens"), int):
            completion_tokens = usage["completion_tokens"]

    queue_wait_ms: float | None = None
    timings = obj.get("timings")
    if isinstance(timings, dict) and isinstance(timings.get("queue_wait_ms"), (int, float)):
        queue_wait_ms = float(timings["queue_wait_ms"])

    return SSEChunk(
        text=text,
        done=False,
        finish_reason=finish_reason,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        queue_wait_ms=queue_wait_ms,
    )


async def iter_sse_events(response: httpx.Response) -> AsyncIterator[str]:
    """Yield raw ``data:`` event payloads from a streaming httpx SSE response."""
    async for line in response.aiter_lines():
        if not line or line.startswith(":"):
            continue
        if line.startswith("data:"):
            yield line[5:].lstrip()


async def stream_chat_completion(
    client: httpx.AsyncClient,
    request: ChatRequest,
    *,
    endpoint: str = "/v1/chat/completions",
) -> StreamOutcome:
    """Issue a streaming chat completion request and record token arrival timestamps."""
    start = time.perf_counter()
    token_ts: list[float] = []
    chunks_text: list[str] = []
    prompt_tokens = 0
    completion_tokens = 0
    queue_wait_ms: float | None = None
    header_queue_ms: float | None = None

    try:
        async with client.stream("POST", endpoint, json=request.to_payload()) as response:
            if response.status_code >= 400:
                body = (await response.aread()).decode("utf-8", errors="replace")[:200]
                e2e = (time.perf_counter() - start) * 1000.0
                return StreamOutcome(
                    ok=False,
                    ttft_ms=None,
                    e2e_ms=e2e,
                    token_timestamps_ms=(),
                    prompt_tokens=0,
                    completion_tokens=0,
                    text="",
                    error=f"HTTP {response.status_code}: {body}",
                )

            q_hdr = response.headers.get("x-queue-wait-ms")
            if q_hdr is not None:
                try:
                    header_queue_ms = float(q_hdr)
                except ValueError:
                    header_queue_ms = None

            async for raw_data in iter_sse_events(response):
                try:
                    parsed = parse_sse_chunk(raw_data)
                except json.JSONDecodeError as exc:
                    e2e = (time.perf_counter() - start) * 1000.0
                    return StreamOutcome(
                        ok=False,
                        ttft_ms=token_ts[0] if token_ts else None,
                        e2e_ms=e2e,
                        token_timestamps_ms=tuple(token_ts),
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        text="".join(chunks_text),
                        queue_wait_ms=(
                            queue_wait_ms if queue_wait_ms is not None else header_queue_ms
                        ),
                        error=f"Invalid SSE JSON: {exc}",
                    )
                if parsed is None:
                    continue
                if parsed.done:
                    break
                if parsed.queue_wait_ms is not None:
                    queue_wait_ms = parsed.queue_wait_ms
                if parsed.prompt_tokens is not None:
                    prompt_tokens = parsed.prompt_tokens
                if parsed.completion_tokens is not None:
                    completion_tokens = parsed.completion_tokens
                if parsed.text:
                    elapsed_ms = (time.perf_counter() - start) * 1000.0
                    token_ts.append(elapsed_ms)
                    chunks_text.append(parsed.text)
    except httpx.HTTPError as exc:
        e2e = (time.perf_counter() - start) * 1000.0
        return StreamOutcome(
            ok=False,
            ttft_ms=token_ts[0] if token_ts else None,
            e2e_ms=e2e,
            token_timestamps_ms=tuple(token_ts),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            text="".join(chunks_text),
            queue_wait_ms=queue_wait_ms if queue_wait_ms is not None else header_queue_ms,
            error=f"{type(exc).__name__}: {exc}",
        )

    e2e = (time.perf_counter() - start) * 1000.0
    if completion_tokens == 0:
        completion_tokens = len(token_ts)
    if prompt_tokens == 0:
        prompt_tokens = max(1, len(request.prompt.split()))

    return StreamOutcome(
        ok=True,
        ttft_ms=token_ts[0] if token_ts else e2e,
        e2e_ms=e2e,
        token_timestamps_ms=tuple(token_ts),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        text="".join(chunks_text),
        queue_wait_ms=queue_wait_ms if queue_wait_ms is not None else header_queue_ms,
    )


class DefaultSSEClient:
    """Default concrete implementation of :class:`SSEClientProtocol`."""

    async def stream(
        self,
        client: httpx.AsyncClient,
        request: ChatRequest,
        *,
        endpoint: str = "/v1/chat/completions",
    ) -> StreamOutcome:
        return await stream_chat_completion(client, request, endpoint=endpoint)
