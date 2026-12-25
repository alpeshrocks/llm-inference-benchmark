"""Async OpenAI-SSE load generator with closed-loop and open-loop Poisson modes."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import httpx
import numpy as np

from llm_bench.backends.openai_sse import (
    ChatRequest,
    DefaultSSEClient,
    SSEClientProtocol,
    StreamOutcome,
)
from llm_bench.contract import (
    BackendKind,
    HardwareInfo,
    InferenceRecord,
    LatencyMetrics,
    MemoryMetrics,
    ModelInfo,
    RunConfig,
    utc_now_iso,
)
from llm_bench.physics import (
    achieved_bandwidth_gbps,
    bandwidth_utilization_pct,
    bytes_to_mib,
    get_reference_model,
    kv_bytes_per_token,
    total_kv_bytes,
    weight_bytes,
)
from llm_bench.stats import DriftReport, detect_linear_drift, percentile

LoadMode = Literal["closed-loop", "open-loop"]


@dataclass(frozen=True)
class SLATarget:
    """Service-level latency thresholds used to compute goodput."""

    ttft_ms_max: float = 250.0
    tpot_ms_max: float = 50.0

    def meets(self, outcome: StreamOutcome) -> bool:
        """Return True iff the request succeeded and satisfied both SLA targets."""
        if not outcome.ok or outcome.ttft_ms is None:
            return False
        if outcome.ttft_ms > self.ttft_ms_max:
            return False
        tpot = outcome.tpot_ms
        return not (tpot is not None and tpot > self.tpot_ms_max)


@dataclass(frozen=True)
class LoadTestConfig:
    """Configuration for a closed-loop or open-loop SSE benchmark window."""

    base_url: str = "http://127.0.0.1:8000"
    endpoint: str = "/v1/chat/completions"
    model: str = "qwen2.5-3b"
    mode: LoadMode = "open-loop"
    num_requests: int = 20
    concurrency: int = 4
    arrival_rate_rps: float = 4.0
    prompt_words: int = 48
    max_tokens: int = 8
    seed: int = 42
    timeout_s: float = 60.0
    sla: SLATarget = SLATarget()


@dataclass(frozen=True)
class LoadTestResult:
    """Aggregated latency, throughput, queueing, SLA goodput, and drift metrics."""

    mode: LoadMode
    num_requests: int
    succeeded: int
    failed: int
    sla_met: int
    elapsed_s: float
    throughput_rps: float
    goodput_rps: float
    sla_pass_rate_pct: float
    ttft_ms_p50: float | None
    ttft_ms_p95: float | None
    tpot_ms_p50: float | None
    tpot_ms_p95: float | None
    e2e_ms_p50: float | None
    e2e_ms_p95: float | None
    queue_wait_ms_p50: float | None
    queue_wait_ms_p95: float | None
    prefill_tok_s: float | None
    decode_tok_s: float | None
    total_prompt_tokens: int
    total_completion_tokens: int
    drift: DriftReport | None
    outcomes: tuple[StreamOutcome, ...]
    arrival_rate_rps: float | None = None
    concurrency: int | None = None
    sla_ttft_ms_max: float = 250.0
    sla_tpot_ms_max: float = 50.0


def generate_poisson_interarrivals(
    rate_rps: float,
    count: int,
    seed: int = 42,
) -> list[float]:
    """Generate deterministic exponential inter-arrival times (seconds) for a Poisson process."""
    if rate_rps <= 0:
        raise ValueError("rate_rps must be positive")
    if count <= 0:
        raise ValueError("count must be positive")
    rng = np.random.default_rng(seed)
    samples = rng.exponential(scale=1.0 / rate_rps, size=count)
    return [float(x) for x in samples]


def _build_prompts(num_requests: int, prompt_words: int, seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    vocab = [
        "token",
        "cache",
        "layer",
        "matrix",
        "batch",
        "kernel",
        "memory",
        "decode",
        "prefill",
        "tensor",
        "stream",
        "vector",
        "window",
        "server",
        "queue",
        "latency",
    ]
    prompts: list[str] = []
    for req_idx in range(num_requests):
        words = rng.choice(vocab, size=max(4, prompt_words), replace=True)
        prompts.append(f"req{req_idx} " + " ".join(str(w) for w in words))
    return prompts


def _summarize_outcomes(
    config: LoadTestConfig,
    outcomes: Sequence[StreamOutcome],
    elapsed_s: float,
) -> LoadTestResult:
    ok_outcomes = [o for o in outcomes if o.ok]
    failed = len(outcomes) - len(ok_outcomes)
    ttfts = [o.ttft_ms for o in ok_outcomes if o.ttft_ms is not None]
    tpots = [o.tpot_ms for o in ok_outcomes if o.tpot_ms is not None]
    e2es = [o.e2e_ms for o in ok_outcomes]
    queues = [o.queue_wait_ms for o in ok_outcomes if o.queue_wait_ms is not None]

    sla_met = sum(1 for o in ok_outcomes if config.sla.meets(o))
    safe_elapsed = max(elapsed_s, 1e-9)
    throughput_rps = len(ok_outcomes) / safe_elapsed
    goodput_rps = sla_met / safe_elapsed
    sla_pass_rate = (sla_met / len(outcomes) * 100.0) if outcomes else 0.0

    total_prompt = sum(o.prompt_tokens for o in ok_outcomes)
    total_completion = sum(o.completion_tokens for o in ok_outcomes)

    prefill_tok_s: float | None = None
    if ttfts and total_prompt > 0:
        # Subtract reported queue wait from TTFT to isolate prefill + first decode step.
        effective_prefill_ms = sum(
            max(0.1, (o.ttft_ms or 0.0) - (o.queue_wait_ms or 0.0))
            for o in ok_outcomes
            if o.ttft_ms is not None
        )
        if effective_prefill_ms > 0:
            prefill_tok_s = total_prompt / (effective_prefill_ms / 1000.0)

    decode_tok_s: float | None = None
    if total_completion > 0:
        decode_tok_s = total_completion / safe_elapsed

    drift: DriftReport | None = None
    if len(e2es) >= 6:
        drift = detect_linear_drift(e2es)

    return LoadTestResult(
        mode=config.mode,
        num_requests=len(outcomes),
        succeeded=len(ok_outcomes),
        failed=failed,
        sla_met=sla_met,
        elapsed_s=elapsed_s,
        throughput_rps=throughput_rps,
        goodput_rps=goodput_rps,
        sla_pass_rate_pct=sla_pass_rate,
        ttft_ms_p50=percentile(ttfts, 50) if ttfts else None,
        ttft_ms_p95=percentile(ttfts, 95) if ttfts else None,
        tpot_ms_p50=percentile(tpots, 50) if tpots else None,
        tpot_ms_p95=percentile(tpots, 95) if tpots else None,
        e2e_ms_p50=percentile(e2es, 50) if e2es else None,
        e2e_ms_p95=percentile(e2es, 95) if e2es else None,
        queue_wait_ms_p50=percentile(queues, 50) if queues else None,
        queue_wait_ms_p95=percentile(queues, 95) if queues else None,
        prefill_tok_s=prefill_tok_s,
        decode_tok_s=decode_tok_s,
        total_prompt_tokens=total_prompt,
        total_completion_tokens=total_completion,
        drift=drift,
        outcomes=tuple(outcomes),
        arrival_rate_rps=config.arrival_rate_rps if config.mode == "open-loop" else None,
        concurrency=config.concurrency if config.mode == "closed-loop" else None,
        sla_ttft_ms_max=config.sla.ttft_ms_max,
        sla_tpot_ms_max=config.sla.tpot_ms_max,
    )


async def run_load_test(
    config: LoadTestConfig,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    sse_client: SSEClientProtocol | None = None,
) -> LoadTestResult:
    """Execute a closed-loop or open-loop Poisson load test against an OpenAI-SSE server."""
    if config.num_requests <= 0:
        raise ValueError("num_requests must be positive")
    if config.mode == "closed-loop" and config.concurrency <= 0:
        raise ValueError("concurrency must be positive for closed-loop mode")
    if config.mode == "open-loop" and config.arrival_rate_rps <= 0:
        raise ValueError("arrival_rate_rps must be positive for open-loop mode")

    client_impl: SSEClientProtocol = sse_client or DefaultSSEClient()
    prompts = _build_prompts(config.num_requests, config.prompt_words, config.seed)
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)

    outcomes: list[StreamOutcome | None] = [None] * config.num_requests

    async with httpx.AsyncClient(
        base_url=config.base_url,
        timeout=config.timeout_s,
        transport=transport,
        limits=limits,
    ) as http:
        start = time.perf_counter()

        if config.mode == "closed-loop":
            sem = asyncio.Semaphore(config.concurrency)

            async def _closed_worker(idx: int) -> None:
                async with sem:
                    req = ChatRequest(
                        model=config.model,
                        prompt=prompts[idx],
                        max_tokens=config.max_tokens,
                    )
                    outcomes[idx] = await client_impl.stream(http, req, endpoint=config.endpoint)

            await asyncio.gather(*(_closed_worker(i) for i in range(config.num_requests)))
        else:
            interarrivals = generate_poisson_interarrivals(
                config.arrival_rate_rps,
                config.num_requests,
                seed=config.seed,
            )
            offsets: list[float] = []
            acc = 0.0
            for idx, delta in enumerate(interarrivals):
                # Launch request 0 immediately to avoid artificial idle lead-in.
                if idx > 0:
                    acc += delta
                offsets.append(acc)

            async def _open_worker(idx: int, delay_s: float) -> None:
                target = start + delay_s
                wait_s = target - time.perf_counter()
                if wait_s > 0:
                    await asyncio.sleep(wait_s)
                req = ChatRequest(
                    model=config.model,
                    prompt=prompts[idx],
                    max_tokens=config.max_tokens,
                )
                outcomes[idx] = await client_impl.stream(http, req, endpoint=config.endpoint)

            await asyncio.gather(*(_open_worker(i, offsets[i]) for i in range(config.num_requests)))

        elapsed_s = time.perf_counter() - start

    completed = [o for o in outcomes if o is not None]
    return _summarize_outcomes(config, completed, elapsed_s)


def load_result_to_record(
    result: LoadTestResult,
    *,
    run_id: str,
    hardware: HardwareInfo,
    model_name: str,
    params_m: float,
    weight_bits: float,
    kv_bits: float,
    backend: BackendKind,
    context_len: int,
    seed: int = 42,
    extra: dict[str, object] | None = None,
    arch_key: str | None = None,
    peak_ram_mb: float | None = None,
) -> InferenceRecord:
    """Convert a :class:`LoadTestResult` into a validated ``inference-contract/v1`` record."""
    w_bytes = weight_bytes(params_m, weight_bits)
    kv_bpt: float | None = None
    achieved_bw: float | None = None
    bw_util: float | None = None

    if arch_key is not None:
        arch = get_reference_model(arch_key)
        kv_bpt = kv_bytes_per_token(arch.num_layers, arch.num_kv_heads, arch.head_dim, kv_bits)
        kv_total = total_kv_bytes(kv_bpt, context_len, batch_size=1)
        if result.tpot_ms_p50 is not None and result.tpot_ms_p50 > 0:
            achieved_bw = achieved_bandwidth_gbps(w_bytes, kv_total, result.tpot_ms_p50)
            bw_util = bandwidth_utilization_pct(achieved_bw, hardware.theoretical_bw_gbps)

    meta: dict[str, object] = {
        "mode": result.mode,
        "num_requests": result.num_requests,
        "succeeded": result.succeeded,
        "failed": result.failed,
        "sla_met": result.sla_met,
        "sla_pass_rate_pct": round(result.sla_pass_rate_pct, 3),
        "sla_ttft_ms_max": result.sla_ttft_ms_max,
        "sla_tpot_ms_max": result.sla_tpot_ms_max,
        "throughput_rps": round(result.throughput_rps, 4),
        "e2e_ms_p50": round(result.e2e_ms_p50, 3) if result.e2e_ms_p50 is not None else None,
        "e2e_ms_p95": round(result.e2e_ms_p95, 3) if result.e2e_ms_p95 is not None else None,
        "queue_wait_ms_p50": (
            round(result.queue_wait_ms_p50, 3) if result.queue_wait_ms_p50 is not None else None
        ),
        "queue_wait_ms_p95": (
            round(result.queue_wait_ms_p95, 3) if result.queue_wait_ms_p95 is not None else None
        ),
        "elapsed_s": round(result.elapsed_s, 4),
        "is_simulated": hardware.is_simulated,
    }
    if result.arrival_rate_rps is not None:
        meta["arrival_rate_rps"] = result.arrival_rate_rps
    if result.concurrency is not None:
        meta["concurrency"] = result.concurrency
    if result.drift is not None:
        meta["drift_direction"] = result.drift.direction
        meta["drift_pct_change"] = round(result.drift.pct_change_total, 2)
    if extra:
        meta.update(extra)

    batch_size = result.concurrency if result.concurrency is not None else 1

    return InferenceRecord(
        run_id=run_id,
        timestamp_utc=utc_now_iso(),
        hardware=hardware,
        model=ModelInfo(
            name=model_name,
            params_m=params_m,
            weight_bits=weight_bits,
            kv_bits=kv_bits,
            backend=backend,
        ),
        config=RunConfig(
            method=result.mode,
            context_len=context_len,
            batch_size=max(1, batch_size),
            seed=seed,
            extra=meta,
        ),
        latency=LatencyMetrics(
            ttft_ms_p50=result.ttft_ms_p50,
            ttft_ms_p95=result.ttft_ms_p95,
            tpot_ms_p50=result.tpot_ms_p50,
            tpot_ms_p95=result.tpot_ms_p95,
            prefill_tok_s=result.prefill_tok_s,
            decode_tok_s=result.decode_tok_s,
            goodput_rps=result.goodput_rps,
        ),
        memory=MemoryMetrics(
            peak_ram_mb=peak_ram_mb,
            weights_mb=bytes_to_mib(w_bytes),
            kv_bytes_per_token=kv_bpt,
            achieved_bw_gbps=achieved_bw,
            bw_utilization_pct=bw_util,
        ),
    )
