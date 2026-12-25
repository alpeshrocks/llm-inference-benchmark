"""Tests for Poisson arrivals, SSE parsing, and in-process closed/open-loop load generation."""

from __future__ import annotations

import math

import numpy as np
import pytest

from llm_bench.backends.fake_server import (
    FakeServerConfig,
    StreamingASGITransport,
    create_fake_app,
)
from llm_bench.backends.openai_sse import parse_sse_chunk
from llm_bench.loadgen import (
    LoadTestConfig,
    SLATarget,
    generate_poisson_interarrivals,
    run_load_test,
)


def test_parse_sse_chunk_variants() -> None:
    done = parse_sse_chunk("[DONE]")
    assert done is not None and done.done is True

    chunk = parse_sse_chunk(
        '{"choices":[{"delta":{"content":"hello"},"finish_reason":null}],'
        '"usage":{"prompt_tokens":12,"completion_tokens":3},'
        '"timings":{"queue_wait_ms":4.5}}'
    )
    assert chunk is not None
    assert chunk.text == "hello"
    assert chunk.prompt_tokens == 12
    assert chunk.completion_tokens == 3
    assert chunk.queue_wait_ms == pytest.approx(4.5)
    assert parse_sse_chunk("   ") is None


def test_poisson_interarrivals_statistical_properties() -> None:
    rate = 5.0
    n = 5000
    samples = np.asarray(generate_poisson_interarrivals(rate_rps=rate, count=n, seed=7))
    expected_mean = 1.0 / rate
    se = expected_mean / math.sqrt(n)
    # Sample mean within 4 standard errors of 1/lambda; CV ~ 1 for Exponential.
    assert abs(float(np.mean(samples)) - expected_mean) < 4.0 * se
    cv = float(np.std(samples) / np.mean(samples))
    assert 0.90 <= cv <= 1.10
    # Deterministic with same seed.
    assert generate_poisson_interarrivals(rate, 20, seed=99) == generate_poisson_interarrivals(
        rate, 20, seed=99
    )


async def test_open_loop_overload_degrades_goodput_and_raises_queue_wait() -> None:
    # Fast scaled server so test completes well under 2 seconds.
    # At time_scale=0.1, each request takes ~17-20 ms with max_concurrency=1 (~50 rps cap).
    sla = SLATarget(ttft_ms_max=30.0, tpot_ms_max=20.0)

    def _transport() -> StreamingASGITransport:
        cfg = FakeServerConfig(
            model_name="qwen2.5-3b",
            weight_bits=4.0,
            kv_bits=16.0,
            bandwidth_gbps=100.0,
            bw_efficiency=0.72,
            prefill_tok_s=1200.0,
            max_concurrency=1,
            time_scale=0.1,
        )
        return StreamingASGITransport(app=create_fake_app(cfg))

    moderate = await run_load_test(
        LoadTestConfig(
            base_url="http://fake.local",
            model="qwen2.5-3b",
            mode="open-loop",
            num_requests=24,
            arrival_rate_rps=40.0,
            prompt_words=32,
            max_tokens=5,
            seed=42,
            sla=sla,
        ),
        transport=_transport(),
    )
    heavy = await run_load_test(
        LoadTestConfig(
            base_url="http://fake.local",
            model="qwen2.5-3b",
            mode="open-loop",
            num_requests=24,
            arrival_rate_rps=180.0,
            prompt_words=32,
            max_tokens=5,
            seed=42,
            sla=sla,
        ),
        transport=_transport(),
    )

    assert moderate.succeeded == 24 and heavy.succeeded == 24
    assert moderate.failed == 0 and heavy.failed == 0
    assert moderate.queue_wait_ms_p95 is not None and heavy.queue_wait_ms_p95 is not None
    assert heavy.queue_wait_ms_p95 > moderate.queue_wait_ms_p95
    assert heavy.ttft_ms_p95 is not None and moderate.ttft_ms_p95 is not None
    assert heavy.ttft_ms_p95 > moderate.ttft_ms_p95
    assert heavy.sla_pass_rate_pct < moderate.sla_pass_rate_pct
    assert heavy.goodput_rps < moderate.goodput_rps


async def test_closed_loop_concurrency_mode_in_process() -> None:
    cfg = FakeServerConfig(
        model_name="qwen2.5-3b",
        max_concurrency=2,
        time_scale=0.05,
    )
    transport = StreamingASGITransport(app=create_fake_app(cfg))
    res = await run_load_test(
        LoadTestConfig(
            base_url="http://fake.local",
            model="qwen2.5-3b",
            mode="closed-loop",
            num_requests=8,
            concurrency=2,
            prompt_words=24,
            max_tokens=4,
            seed=11,
            sla=SLATarget(ttft_ms_max=100.0, tpot_ms_max=50.0),
        ),
        transport=transport,
    )
    assert res.succeeded == 8
    assert res.failed == 0
    assert res.decode_tok_s is not None and res.decode_tok_s > 0
    assert res.prefill_tok_s is not None and res.prefill_tok_s > 0
    assert res.tpot_ms_p50 is not None and res.tpot_ms_p50 > 0.5
    assert res.goodput_rps > 0
