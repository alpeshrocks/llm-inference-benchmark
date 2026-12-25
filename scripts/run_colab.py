"""Colab Pro GPU benchmark runner for ``llm-inference-benchmark``.

Targets an already-running OpenAI-compatible ``vLLM`` or CUDA ``llama-server`` endpoint
serving ungated ``Qwen/Qwen2.5-7B-Instruct`` (or ``1.5B`` on smaller GPUs) and writes
validated ``inference-contract/v1`` records to ``results/colab/*.jsonl``.
"""

from __future__ import annotations

import argparse
import asyncio
import subprocess
from pathlib import Path

from llm_bench.contract import HardwareInfo, InferenceRecord, write_jsonl
from llm_bench.loadgen import LoadTestConfig, SLATarget, load_result_to_record, run_load_test
from llm_bench.physics import get_hardware, get_reference_model
from llm_bench.stats import host_load_avg_1m


def _detect_cuda_hardware_key() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        first = out.splitlines()[0]
        name, mem_str = [part.strip() for part in first.split(",", 1)]
        lower = name.lower()
        mem_gb = float(mem_str) / 1024.0
        if "a100" in lower:
            return "nvidia-a100-80" if mem_gb >= 60.0 else "nvidia-a100-40"
        if "l4" in lower:
            return "nvidia-l4"
        if "t4" in lower:
            return "nvidia-t4"
    except Exception:
        pass
    return "nvidia-l4"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sweep open-loop Poisson and closed-loop loads against vLLM or llama-server.",
    )
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--backend", choices=["vllm", "llama.cpp"], default="vllm")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--arch-key", default="qwen2.5-7b")
    parser.add_argument(
        "--hardware",
        choices=["auto", "nvidia-t4", "nvidia-l4", "nvidia-a100-40", "nvidia-a100-80"],
        default="auto",
    )
    parser.add_argument("--weight-bits", type=float, default=16.0)
    parser.add_argument("--kv-bits", type=float, default=16.0)
    parser.add_argument("--rates", type=float, nargs="+", default=[0.5, 1.0, 2.0, 4.0, 6.0])
    parser.add_argument("--concurrencies", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--requests", type=int, default=24)
    parser.add_argument("--prompt-words", type=int, default=256)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--sla-ttft-ms", type=float, default=500.0)
    parser.add_argument("--sla-tpot-ms", type=float, default=40.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="results/colab/colab_vllm_sweep.jsonl")
    return parser.parse_args()


async def run_sweep(args: argparse.Namespace) -> list[InferenceRecord]:
    hw_key = _detect_cuda_hardware_key() if args.hardware == "auto" else args.hardware
    spec = get_hardware(hw_key)
    arch = get_reference_model(args.arch_key)
    hw_info = HardwareInfo(
        device="cuda",
        chip_or_gpu=spec.chip_or_gpu,
        memory_gb=spec.memory_gb,
        theoretical_bw_gbps=spec.theoretical_bw_gbps,
        load_avg_1m=round(host_load_avg_1m(), 2),
        is_simulated=False,
    )
    sla = SLATarget(ttft_ms_max=args.sla_ttft_ms, tpot_ms_max=args.sla_tpot_ms)
    records: list[InferenceRecord] = []

    for conc in args.concurrencies:
        cfg = LoadTestConfig(
            base_url=args.url,
            model=args.model,
            mode="closed-loop",
            num_requests=args.requests,
            concurrency=conc,
            prompt_words=args.prompt_words,
            max_tokens=args.max_tokens,
            seed=args.seed,
            timeout_s=120.0,
            sla=sla,
        )
        res = await run_load_test(cfg)
        records.append(
            load_result_to_record(
                res,
                run_id=f"colab-{args.backend}-{hw_key}-closed-c{conc}",
                hardware=hw_info,
                model_name=args.model,
                params_m=arch.params_m,
                weight_bits=args.weight_bits,
                kv_bits=args.kv_bits,
                backend=args.backend,
                context_len=args.prompt_words + args.max_tokens,
                seed=args.seed,
                arch_key=args.arch_key,
            )
        )

    for rate in args.rates:
        cfg = LoadTestConfig(
            base_url=args.url,
            model=args.model,
            mode="open-loop",
            num_requests=args.requests,
            arrival_rate_rps=rate,
            prompt_words=args.prompt_words,
            max_tokens=args.max_tokens,
            seed=args.seed,
            timeout_s=120.0,
            sla=sla,
        )
        res = await run_load_test(cfg)
        records.append(
            load_result_to_record(
                res,
                run_id=f"colab-{args.backend}-{hw_key}-open-{rate:g}rps",
                hardware=hw_info,
                model_name=args.model,
                params_m=arch.params_m,
                weight_bits=args.weight_bits,
                kv_bits=args.kv_bits,
                backend=args.backend,
                context_len=args.prompt_words + args.max_tokens,
                seed=args.seed,
                arch_key=args.arch_key,
            )
        )

    return records


def main() -> int:
    args = parse_args()
    records = asyncio.run(run_sweep(args))
    out_path = Path(args.out)
    write_jsonl(out_path, records)
    print(f"Wrote {len(records)} records to {out_path}")
    for rec in records:
        lat = rec.latency
        mem = rec.memory
        ttft = f"{lat.ttft_ms_p50:.1f}/{lat.ttft_ms_p95:.1f}" if lat and lat.ttft_ms_p50 else "-"
        tpot = f"{lat.tpot_ms_p50:.2f}" if lat and lat.tpot_ms_p50 else "-"
        gp = f"{lat.goodput_rps:.2f}" if lat and lat.goodput_rps is not None else "-"
        bw = f"{mem.bw_utilization_pct:.1f}%" if mem and mem.bw_utilization_pct else "-"
        print(f"  {rec.run_id:<36} ttft={ttft}ms  tpot={tpot}ms  goodput={gp}rps  bw={bw}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
