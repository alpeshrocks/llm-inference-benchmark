"""Probe client for ``agent-serve`` ``GET /stats`` telemetry payloads."""

from __future__ import annotations

from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field


class BlockPoolStats(BaseModel):
    """Paged KV block pool counts exposed by ``agent-serve``."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    in_use: int = Field(default=0, ge=0)
    idle: int = Field(default=0, ge=0)
    free: int = Field(default=0, ge=0)

    @property
    def total(self) -> int:
        return self.in_use + self.idle + self.free

    @property
    def utilization_pct(self) -> float:
        if self.total == 0:
            return 0.0
        return (self.in_use / self.total) * 100.0


class AgentServeStats(BaseModel):
    """Validated view of ``GET /stats`` across legacy and enriched ``agent-serve`` versions."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    # Legacy counters emitted by agent-serve core.
    passes: int = Field(default=0, ge=0)
    prompt_tokens: int = Field(default=0, ge=0)
    cached_tokens: int = Field(default=0, ge=0)
    prompt_computed: int = Field(default=0, ge=0)
    recomputed: int = Field(default=0, ge=0)
    decoded: int = Field(default=0, ge=0)
    preemptions: int = Field(default=0, ge=0)
    holds: int = Field(default=0, ge=0)
    holds_used: int = Field(default=0, ge=0)
    holds_expired: int = Field(default=0, ge=0)
    holds_broken: int = Field(default=0, ge=0)
    waiting: int = Field(default=0, ge=0)
    running: int = Field(default=0, ge=0)
    blocks: BlockPoolStats = Field(default_factory=BlockPoolStats)
    bytes_per_block: int = Field(default=0, ge=0)

    # Optional enriched telemetry fields.
    kv_quant_mode: str | None = None
    prompt_tokens_total: int | None = Field(default=None, ge=0)
    decode_tokens_total: int | None = Field(default=None, ge=0)

    @property
    def effective_prompt_tokens(self) -> int:
        if self.prompt_tokens_total is not None:
            return self.prompt_tokens_total
        return self.prompt_tokens

    @property
    def effective_decode_tokens(self) -> int:
        if self.decode_tokens_total is not None:
            return self.decode_tokens_total
        return self.decoded

    @property
    def kv_pool_mb(self) -> float:
        return (self.blocks.total * self.bytes_per_block) / (1024.0 * 1024.0)

    @property
    def kv_in_use_mb(self) -> float:
        return (self.blocks.in_use * self.bytes_per_block) / (1024.0 * 1024.0)

    @property
    def prefix_cache_hit_pct(self) -> float:
        total = self.effective_prompt_tokens
        if total <= 0:
            return 0.0
        return (self.cached_tokens / total) * 100.0


def parse_agent_serve_stats(payload: dict[str, Any]) -> AgentServeStats:
    """Validate a raw ``/stats`` JSON dictionary into :class:`AgentServeStats`."""
    return AgentServeStats.model_validate(payload)


async def probe_agent_serve(
    base_url: str = "http://127.0.0.1:8000",
    *,
    stats_path: str = "/stats",
    timeout_s: float = 10.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> AgentServeStats:
    """Fetch and validate ``GET /stats`` from a live or in-process ASGI ``agent-serve`` instance."""
    async with httpx.AsyncClient(
        base_url=base_url,
        timeout=timeout_s,
        transport=transport,
    ) as client:
        response = await client.get(stats_path)
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object from {stats_path}, got {type(data).__name__}")
        return parse_agent_serve_stats(data)
