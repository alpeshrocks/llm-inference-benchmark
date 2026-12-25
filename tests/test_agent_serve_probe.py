"""Tests for ``agent-serve`` ``GET /stats`` probe across legacy and enriched schemas."""

from __future__ import annotations

import httpx
import pytest
from fastapi import FastAPI

from llm_bench.backends.agent_serve_probe import probe_agent_serve
from llm_bench.backends.fake_server import FakeServerConfig, create_fake_app


async def test_probe_legacy_stats_payload() -> None:
    app = FastAPI()

    @app.get("/stats")
    async def stats() -> dict[str, object]:
        return {
            "passes": 42,
            "prompt_tokens": 500,
            "cached_tokens": 125,
            "prompt_computed": 375,
            "recomputed": 0,
            "decoded": 120,
            "preemptions": 1,
            "holds": 2,
            "holds_used": 1,
            "holds_expired": 1,
            "holds_broken": 0,
            "waiting": 1,
            "running": 2,
            "blocks": {"in_use": 12, "idle": 4, "free": 16},
            "bytes_per_block": 524288,
        }

    parsed = await probe_agent_serve(
        "http://legacy.local",
        transport=httpx.ASGITransport(app=app),
    )
    assert parsed.kv_quant_mode is None
    assert parsed.effective_prompt_tokens == 500
    assert parsed.effective_decode_tokens == 120
    assert parsed.prefix_cache_hit_pct == pytest.approx(25.0)
    assert parsed.blocks.total == 32
    assert parsed.blocks.utilization_pct == pytest.approx(37.5)
    assert parsed.kv_pool_mb == pytest.approx(16.0)
    assert parsed.kv_in_use_mb == pytest.approx(6.0)


async def test_probe_enriched_stats_from_fake_server() -> None:
    app = create_fake_app(
        FakeServerConfig(
            model_name="qwen2.5-3b",
            kv_bits=8.0,
            kv_quant_mode="q8_0",
            total_blocks=64,
        )
    )
    parsed = await probe_agent_serve(
        "http://fake.local",
        transport=httpx.ASGITransport(app=app),
    )
    assert parsed.kv_quant_mode == "q8_0"
    assert parsed.prompt_tokens_total == 0
    assert parsed.decode_tokens_total == 0
    assert parsed.blocks.total == 64
    assert parsed.bytes_per_block > 0
