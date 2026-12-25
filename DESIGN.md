# Design Notes

## 1. Roofline Model

Single-token autoregressive decode is almost always limited by memory bandwidth rather than floating-point compute. Each decode step reads the model weights once per batch and reads the active KV cache for every sequence in the batch:

```text
weight_bytes        = params_m * 1e6 * (weight_bits / 8)
kv_bytes_per_token  = 2 * num_layers * num_kv_heads * head_dim * (kv_bits / 8)
total_kv_bytes      = kv_bytes_per_token * context_len * batch_size
bytes_per_step      = weight_bytes + total_kv_bytes
min_tpot_ms         = (bytes_per_step / (bandwidth_gbps * 1e9)) * 1000
```

Achieved bandwidth and utilization invert the bound using measured median TPOT:

```text
achieved_bw_gbps    = (weight_bytes + total_kv_bytes) / (tpot_ms / 1000) / 1e9
bw_utilization_pct  = 100 * (achieved_bw_gbps / theoretical_bw_gbps)
```

To classify whether a decode configuration is memory-bound or compute-bound:

```text
arithmetic_intensity = (2 * params_m * 1e6 * batch_size) / bytes_per_step
ridge_point          = (peak_fp16_tflops * 1e12) / (theoretical_bw_gbps * 1e9)
```

When `arithmetic_intensity < ridge_point`, throughput scales with bytes saved (quantization, KV compression, or higher-bandwidth hardware) rather than peak FLOPs.

## 2. Closed-Loop vs Open-Loop Poisson Queueing

Two request-generation patterns behave very differently near saturation:

- **Closed-loop (fixed concurrency `c`)**: A worker issues request `k+1` only after request `k` finishes. If the server slows down, the client automatically slows down too. This hides queueing collapse and underestimates tail TTFT.
- **Open-loop (Poisson arrivals at rate `lambda` req/s)**: Requests arrive with exponential inter-arrival times `Exp(1 / lambda)` independent of server latency. When `lambda` approaches or exceeds service capacity `mu * slots`, queue length and wait time grow rapidly, exposing real tail latency degradation.

This benchmark uses a seeded `numpy.random.default_rng(seed).exponential(1 / rate_rps, n)` schedule so open-loop runs are reproducible across engine changes.

## 3. SLA Goodput

Raw throughput counts every completed request regardless of latency. A saturated server can show flat raw throughput while missing latency targets on nearly every request.

We define SLA goodput as:

```text
goodput_rps = count(req: ok AND ttft_ms <= ttft_sla AND tpot_ms <= tpot_sla) / elapsed_s
```

Goodput rises with offered load while headroom exists, peaks near the knee, and collapses once queueing pushes TTFT or batch contention pushes TPOT past the SLA limits.

## 4. Fixed-RAM Pareto Frontier

Comparing models on latency or quality alone hides memory constraints on laptops and single-GPU servers. `pareto.py` filters candidates against fixed RAM envelopes (4, 8, 12, and 24 GB) and classifies points in `(quality ↑, peak_ram_mb ↓, tpot_ms ↓)` space:

- Point `A` dominates `B` if `A` is no worse on all three objectives and strictly better on at least one.
- Points not dominated by any other fitting candidate form the frontier.
- Points exceeding the envelope are reported separately as infeasible.

## 5. Frozen Cross-Repo Contract (`inference-contract/v1`)

All JSONL outputs validate against `InferenceRecord` (`src/llm_bench/contract.py`) with `extra="forbid"` and `frozen=True`. That allows records from `llm-quantization-lab`, `llm-kv-cache-compression`, and `llm-inference-benchmark` to be combined directly into `llm-bench pareto --input ...`.

## 6. Design Trade-Offs

- **Zero heavy ML dependencies**: No `torch` requirement keeps install and CI fast and portable.
- **Pure-SVG plotting**: Avoids `matplotlib` build weight and produces deterministic diff-friendly charts.
- **In-process ASGI transport**: Injecting `httpx.ASGITransport` lets `loadgen` benchmark `fake_server` (or any FastAPI server) deterministically with no open TCP ports and no sandbox issues.
- **Drift detection**: `stats.detect_linear_drift` runs OLS across sustained benchmark latencies to flag thermal throttling or progressive slowdown when `|pct_change| >= 5%` and `R^2 >= 0.5`.

## 7. Colab Pro Plan

The offline suite measures physics bounds and simulated ASGI queueing behavior. Real GPU numbers for `Qwen/Qwen2.5-7B-Instruct` will be collected on Colab Pro (L4 24 GB and A100 40 GB/80 GB) using `scripts/run_colab.py` and `notebooks/colab_inference_benchmark.ipynb`:

1. Start `vLLM` (FP16) or CUDA `llama-server` (Q4_K_M) serving `Qwen/Qwen2.5-7B-Instruct`.
2. Run closed-loop concurrency sweeps `[1, 2, 4, 8, 16]` and open-loop Poisson sweeps `[0.5, 1, 2, 3, 4, 6]` req/s.
3. Save validated JSONL outputs to `results/colab/` and compare achieved GB/s against `nvidia-l4` (300 GB/s) and `nvidia-a100-40` (1555 GB/s) roofline floors.
