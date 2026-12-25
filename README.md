# llm-inference-benchmark

Physics-grounded LLM inference benchmark suite with roofline modeling, open-loop Poisson and closed-loop OpenAI-SSE load generation, SLA goodput, and fixed-RAM Pareto analysis.

## What I found

All tables below are generated from validated `inference-contract/v1` JSONL files under `results/` via `make results`. The roofline table is analytical, the load-test table uses the in-process simulated FastAPI ASGI server (`is_simulated=true`), and the Pareto quality column uses illustrative synthetic scores until real eval JSONL files are imported.

### Roofline bounds (analytical hardware specs)

<!-- results:roofline:start -->
| Hardware | Model | Bits (W/KV) | Ctx | Weights (MiB) | KV B/tok | Min TPOT (ms) | Peak tok/s | AI (F/B) | Regime |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Apple M3 (16 GB unified) | llama-3.2-1b | W4/KV16 | 2048 | 588.9 | 32768 | 6.85 | 146.1 | 3.61 | memory-bound |
| Apple M3 (16 GB unified) | qwen2.5-3b | W4/KV16 | 2048 | 1471.5 | 36864 | 16.18 | 61.8 | 3.81 | memory-bound |
| Apple M3 (16 GB unified) | qwen2.5-3b | W4/KV4 | 8192 | 1471.5 | 9216 | 16.18 | 61.8 | 3.81 | memory-bound |
| Apple M3 (16 GB unified) | qwen2.5-7b | W4/KV16 | 4096 | 3631.6 | 57344 | 40.43 | 24.7 | 3.77 | memory-bound |
| Apple M3 (16 GB unified) | qwen2.5-7b | W4/KV4 | 8192 | 3631.6 | 14336 | 39.25 | 25.5 | 3.88 | memory-bound |
| Apple M3 Pro | qwen2.5-7b | W4/KV16 | 4096 | 3631.6 | 57344 | 26.95 | 37.1 | 3.77 | memory-bound |
| Apple M3 Max | qwen2.5-14b | W4/KV16 | 4096 | 7042.9 | 196608 | 20.48 | 48.8 | 3.61 | memory-bound |
| NVIDIA T4 (16 GB GDDR6) | qwen2.5-7b | W4/KV16 | 4096 | 3631.6 | 57344 | 12.63 | 79.2 | 3.77 | memory-bound |
| NVIDIA L4 (24 GB GDDR6) | qwen2.5-7b | W4/KV16 | 4096 | 3631.6 | 57344 | 13.48 | 74.2 | 3.77 | memory-bound |
| NVIDIA L4 (24 GB GDDR6) | qwen2.5-7b | W16/KV16 | 4096 | 14526.4 | 57344 | 51.56 | 19.4 | 0.98 | memory-bound |
| NVIDIA A100-SXM4-40GB | qwen2.5-7b | W16/KV16 | 4096 | 14526.4 | 57344 | 9.95 | 100.5 | 0.98 | memory-bound |
| NVIDIA A100-SXM4-80GB | qwen2.5-14b | W16/KV16 | 4096 | 28171.5 | 196608 | 14.88 | 67.2 | 0.97 | memory-bound |
<!-- results:roofline:end -->

### Closed-loop vs open-loop Poisson load test (simulated ASGI server)

Simulated `qwen2.5-3b` W4/KV16 server modeled at Apple M3 bandwidth (100 GB/s, 72% efficiency, `max_concurrency=2`, SLA `TTFT <= 150 ms`, `TPOT <= 40 ms`).

<!-- results:loadtest:start -->
| Mode | Load | N | Throughput (rps) | SLA Goodput (rps) | SLA Pass % | TTFT p50/p95 (ms) | TPOT p50/p95 (ms) | Queue p95 (ms) | Errors |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |
| closed-loop | c=1 | 16 | 5.56 | 5.56 | 100.0% | 65.4 / 68.1 | 22.7 / 22.8 | 0.0 | 0 |
| closed-loop | c=2 | 16 | 9.81 | 9.81 | 100.0% | 72.7 / 74.2 | 26.4 / 26.7 | 0.0 | 0 |
| closed-loop | c=4 | 16 | 9.92 | 1.24 | 12.5% | 272.5 / 276.0 | 26.3 / 26.4 | 204.3 | 0 |
| closed-loop | c=8 | 16 | 9.96 | 1.25 | 12.5% | 669.8 / 673.7 | 26.1 / 26.5 | 601.3 | 0 |
| open-loop | 2.0 rps | 16 | 1.85 | 1.85 | 100.0% | 66.4 / 75.5 | 23.6 / 26.4 | 0.0 | 0 |
| open-loop | 5.0 rps | 16 | 4.48 | 4.20 | 93.8% | 68.9 / 106.1 | 25.6 / 26.6 | 31.6 | 0 |
| open-loop | 8.0 rps | 16 | 6.72 | 5.46 | 81.2% | 74.2 / 200.0 | 26.2 / 26.5 | 129.2 | 0 |
| open-loop | 11.0 rps | 16 | 7.94 | 3.97 | 50.0% | 159.3 / 312.4 | 26.3 / 26.7 | 239.6 | 0 |
| open-loop | 15.0 rps | 16 | 9.04 | 2.82 | 31.2% | 252.7 / 503.8 | 26.3 / 26.9 | 429.9 | 0 |
<!-- results:loadtest:end -->

![Open-loop Poisson goodput curve](docs/goodput_curve.svg)

### Fixed-RAM Pareto frontier (8 GB envelope, synthetic quality)

RAM and TPOT values are derived from the Apple M3 roofline at `context_len=4096` with a 1.25x runtime overhead multiplier and 72% assumed bandwidth efficiency. Quality scores are synthetic placeholders (`is_simulated=true`).

<!-- results:pareto:start -->
| Config | Quality (sim) | Peak RAM (MiB) | TPOT (ms) | Status | Dominated by |
| --- | ---: | ---: | ---: | --- | --- |
| qwen2.5-7b W4/KV16 | 0.84 | 4819.5 | 56.15 | frontier | - |
| qwen2.5-7b W4/KV8 | 0.83 | 4679.5 | 54.52 | frontier | - |
| qwen2.5-7b W4/KV4 | 0.82 | 4609.5 | 53.70 | frontier | - |
| qwen2.5-3b W8/KV16 | 0.74 | 3858.8 | 44.96 | frontier | - |
| qwen2.5-3b W4/KV16 | 0.73 | 2019.4 | 23.53 | frontier | - |
| qwen2.5-3b W4/KV8 | 0.72 | 1929.4 | 22.48 | frontier | - |
| qwen2.5-3b W4/KV4 | 0.71 | 1884.4 | 21.95 | frontier | - |
| llama-3.2-1b W8/KV16 | 0.59 | 1632.2 | 19.02 | frontier | - |
| llama-3.2-1b W4/KV16 | 0.58 | 896.1 | 10.44 | frontier | - |
| llama-3.2-1b W4/KV4 | 0.56 | 776.1 | 9.04 | frontier | - |
| qwen2.5-3b W16/KV16 | 0.74 | 7537.6 | 87.82 | dominated | qwen2.5-3b W8/KV16 |
| llama-3.2-3b W4/KV16 | 0.70 | 2475.1 | 28.84 | dominated | qwen2.5-3b W4/KV4 |
| qwen2.5-14b W4/KV16 | 0.90 | 9763.6 | 113.75 | exceeds 8 GB | - |
| qwen2.5-14b W4/KV4 | 0.89 | 9043.6 | 105.37 | exceeds 8 GB | - |
| qwen2.5-7b W8/KV16 | 0.85 | 9359.0 | 109.04 | exceeds 8 GB | - |
<!-- results:pareto:end -->

![Pareto frontier](docs/pareto_frontier.svg)

<!-- results:colab:start -->
## Measured on Colab Pro GPU (Real Open-Weight Models)

Real GPU runs from `results/colab/*.jsonl` (`is_simulated=false`). `Qwen/Qwen2.5-7B-Instruct` sweeps require >= 20 GB VRAM (L4/A100).

| Run | GPU | Model | TTFT p50/p95 (ms) | TPOT p50 (ms) | Decode (tok/s) | Goodput (rps) | BW Util (%) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `colab-vllm-nvidia-t4-closed-c1` | `NVIDIA T4 (16 GB GDDR6)` | `Qwen/Qwen2.5-3B-Instruct` | 133.7 / 264.9 | 30.17 | 28.8 | 0.43 | 64.1% |
| `colab-vllm-nvidia-t4-closed-c2` | `NVIDIA T4 (16 GB GDDR6)` | `Qwen/Qwen2.5-3B-Instruct` | 99.6 / 108.7 | 29.95 | 64.5 | 1.01 | 64.5% |
| `colab-vllm-nvidia-t4-closed-c4` | `NVIDIA T4 (16 GB GDDR6)` | `Qwen/Qwen2.5-3B-Instruct` | 141.9 / 154.0 | 32.09 | 118.4 | 1.85 | 60.2% |
| `colab-vllm-nvidia-t4-closed-c8` | `NVIDIA T4 (16 GB GDDR6)` | `Qwen/Qwen2.5-3B-Instruct` | 231.1 / 250.3 | 34.18 | 213.7 | 3.34 | 56.5% |
| `colab-vllm-nvidia-t4-open-0.5rps` | `NVIDIA T4 (16 GB GDDR6)` | `Qwen/Qwen2.5-3B-Instruct` | 88.6 / 155.1 | 32.72 | 31.2 | 0.35 | 59.1% |
| `colab-vllm-nvidia-t4-open-1rps` | `NVIDIA T4 (16 GB GDDR6)` | `Qwen/Qwen2.5-3B-Instruct` | 114.6 / 154.4 | 32.72 | 59.9 | 0.86 | 59.1% |
| `colab-vllm-nvidia-t4-open-2rps` | `NVIDIA T4 (16 GB GDDR6)` | `Qwen/Qwen2.5-3B-Instruct` | 119.9 / 145.3 | 33.75 | 111.1 | 1.74 | 57.3% |
| `colab-vllm-nvidia-t4-open-4rps` | `NVIDIA T4 (16 GB GDDR6)` | `Qwen/Qwen2.5-3B-Instruct` | 122.4 / 158.9 | 37.30 | 191.0 | 2.98 | 51.8% |
| `colab-vllm-nvidia-t4-open-6rps` | `NVIDIA T4 (16 GB GDDR6)` | `Qwen/Qwen2.5-3B-Instruct` | 136.2 / 174.6 | 41.71 | 243.5 | 1.11 | 46.3% |

Notebook: [`notebooks/colab_inference_benchmark.ipynb`](notebooks/colab_inference_benchmark.ipynb).
<!-- results:colab:end -->

## Quick start

```bash
uv sync
make check
make demo
make results
```

Common CLI commands:

```bash
uv run llm-bench roofline --hardware apple-m3 --model qwen2.5-7b --weight-bits 4 --kv-bits 16 --context-len 4096
uv run llm-bench loadtest --fake --mode open-loop --rate 8 --requests 20
uv run llm-bench probe-agent-serve --fake
uv run llm-bench pareto --envelope-gb 8
```

## How it works

```mermaid
flowchart LR
  A["Hardware + Model Specs"] --> B["physics.py (Roofline)"]
  C["OpenAI-SSE Server / fake_server"] --> D["loadgen.py (Closed & Poisson Open-Loop)"]
  C --> E["agent_serve_probe.py (/stats)"]
  B --> F["inference-contract/v1 JSONL"]
  D --> F
  F --> G["pareto.py (4/8/12/24 GB Envelopes)"]
  F --> H["report.py (RESULTS.md, SVGs, README)"]
  G --> H
```

- `src/llm_bench/contract.py`: frozen `inference-contract/v1` Pydantic v2 schema shared with `llm-quantization-lab` and `llm-kv-cache-compression`.
- `src/llm_bench/physics.py`: hardware catalog (`apple-m3`, `apple-m3-pro`, `apple-m3-max`, `nvidia-t4`, `nvidia-l4`, `nvidia-a100-40`, `nvidia-a100-80`), KV cache sizing, min TPOT, achieved GB/s, arithmetic intensity, and ridge points.
- `src/llm_bench/loadgen.py`: async OpenAI-SSE client supporting closed-loop concurrency, seeded open-loop Poisson arrivals, injectable `httpx.AsyncBaseTransport`, queueing delay, and SLA goodput.
- `src/llm_bench/backends/agent_serve_probe.py`: parses legacy and enriched `agent-serve` `GET /stats` JSON (`kv_quant_mode`, `prompt_tokens_total`, `decode_tokens_total`, `bytes_per_block`, `blocks`).
- `src/llm_bench/backends/fake_server.py`: deterministic in-process FastAPI SSE server simulating bandwidth-bound decode, prefill cost, and finite-slot queueing.
- `src/llm_bench/pareto.py`: dominance classification and frontier extraction across fixed RAM envelopes.
- `src/llm_bench/stats.py`: deterministic bootstrap 95% CI, percentiles, OLS drift/thermal slope detection, load average, and RSS readers.

## How it was tested

Unit, property, and in-process integration tests live under `tests/`:

- Roofline math, KV sizing, and ridge-point regime classification.
- Deterministic bootstrap CI, percentile bounds, and OLS drift detection.
- Pareto dominance and Hypothesis property tests verifying no frontier point is dominated and every non-frontier fitting point is dominated by at least one frontier point.
- Poisson inter-arrival statistical test (sample mean and coefficient of variation).
- Closed-loop vs open-loop SSE load tests against `fake_server` verifying queueing delay rises and SLA goodput degrades under overload.
- `agent-serve` probe tests covering legacy and enriched `/stats` payloads.
- `inference-contract/v1` schema validation and CLI smoke tests (`demo`, `report`, `roofline`, `pareto`, `probe-agent-serve`).

## Limits and failures seen

- `httpx.ASGITransport` buffers all `http.response.body` chunks before returning the response, which collapsed in-process `TPOT` to `0.0 ms` and inflated `TTFT` to full end-to-end latency on the first pass. `StreamingASGITransport` in `src/llm_bench/backends/fake_server.py` fixes this by forwarding chunks incrementally through an `asyncio.Queue`.
- Simulated load-test runs use `asyncio.sleep` inside an in-process ASGI server; they validate queueing dynamics, SSE parsing, and goodput accounting, not kernel efficiency or Metal/CUDA memory controllers.
- `fake_server` approximates prefill cost as linear in prompt token count and applies a simple linear batch-contention factor instead of full continuous-batching iteration-level scheduling.
- Pareto quality numbers in `results/pareto_synthetic.jsonl` are placeholders until real evaluation runs are supplied via `--input`.
- Real wall-clock timing inside Python's event loop has small jitter (~1-2 ms) under macOS host load, which is why `load_avg_1m` is captured on every record.

## Credits

- Designed to interoperate with [`agent-serve`](https://github.com/alpeshrocks/agent-serve) via OpenAI-compatible SSE streaming and `GET /stats` telemetry probing.
- Shares the frozen `inference-contract/v1` schema with `llm-quantization-lab` and `llm-kv-cache-compression`.
- License: MIT (2026, Alpesh Shinde).
