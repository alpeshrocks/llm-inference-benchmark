# Benchmark Results

All tables below are generated directly from raw `inference-contract/v1` JSONL files under `results/` by `llm-bench report`.

Note on provenance: the roofline table uses analytical hardware specs; the load-test table runs against the in-process simulated FastAPI ASGI server (`is_simulated=true`); the Pareto quality column uses illustrative synthetic scores until real eval records are imported.

## 1. Physics Roofline Estimates

Source: `results/roofline.jsonl`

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

## 2. Simulated ASGI Load Tests (Closed-Loop vs Open-Loop Poisson)

Source: `results/loadtest_simulated.jsonl` (in-process `fake_server`, Apple M3 100 GB/s model, 72% efficiency, `max_concurrency=2`).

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

![Open-loop goodput curve](../docs/goodput_curve.svg)

## 3. Fixed-RAM Pareto Analysis (8 GB Envelope, Synthetic Quality)

Source: `results/pareto_synthetic.jsonl`

| Envelope (GB) | Fitting Configs | Frontier Configs | Best Quality on Frontier |
| ---: | ---: | ---: | --- |
| 4 | 8 | 7 | qwen2.5-3b W8/KV16 |
| 8 | 12 | 10 | qwen2.5-7b W4/KV16 |
| 12 | 15 | 12 | qwen2.5-14b W4/KV16 |
| 24 | 15 | 12 | qwen2.5-14b W4/KV16 |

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

![Pareto frontier](../docs/pareto_frontier.svg)

## 4. Not yet run (Colab Pro GPU / real engine sweeps)

No Colab Pro GPU JSONL files found yet. Run `scripts/run_colab.py` on an L4 or A100 runtime.
