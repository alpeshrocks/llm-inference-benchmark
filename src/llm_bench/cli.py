"""Command-line interface for ``llm-bench``."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import httpx

from llm_bench.backends.agent_serve_probe import probe_agent_serve
from llm_bench.backends.fake_server import (
    FakeServerConfig,
    StreamingASGITransport,
    create_fake_app,
)
from llm_bench.contract import (
    HardwareInfo,
    InferenceRecord,
    LatencyMetrics,
    MemoryMetrics,
    ModelInfo,
    QualityMetrics,
    RunConfig,
    read_jsonl,
    utc_now_iso,
    write_jsonl,
)
from llm_bench.loadgen import (
    LoadMode,
    LoadTestConfig,
    SLATarget,
    load_result_to_record,
    run_load_test,
)
from llm_bench.pareto import (
    classify_pareto,
    default_synthetic_candidates,
    points_from_records,
)
from llm_bench.physics import (
    HARDWARE_CATALOG,
    REFERENCE_MODELS,
    bytes_to_mib,
    estimate_roofline,
    get_hardware,
    get_reference_model,
)
from llm_bench.report import (
    build_reports,
    format_loadtest_table,
    format_pareto_table,
    format_roofline_table,
)
from llm_bench.stats import host_load_avg_1m, process_rss_mb


def _sim_hardware_info(hw_key: str = "apple-m3") -> HardwareInfo:
    spec = get_hardware(hw_key)
    return HardwareInfo(
        device="simulated",
        chip_or_gpu=f"{spec.chip_or_gpu} [simulated ASGI]",
        memory_gb=spec.memory_gb,
        theoretical_bw_gbps=spec.theoretical_bw_gbps,
        load_avg_1m=round(host_load_avg_1m(), 2),
        is_simulated=True,
    )


def _generate_roofline_records() -> list[InferenceRecord]:
    load_avg = round(host_load_avg_1m(), 2)
    matrix: list[tuple[str, str, float, float, int]] = [
        ("apple-m3", "llama-3.2-1b", 4.0, 16.0, 2048),
        ("apple-m3", "qwen2.5-3b", 4.0, 16.0, 2048),
        ("apple-m3", "qwen2.5-3b", 4.0, 4.0, 8192),
        ("apple-m3", "qwen2.5-7b", 4.0, 16.0, 4096),
        ("apple-m3", "qwen2.5-7b", 4.0, 4.0, 8192),
        ("apple-m3-pro", "qwen2.5-7b", 4.0, 16.0, 4096),
        ("apple-m3-max", "qwen2.5-14b", 4.0, 16.0, 4096),
        ("nvidia-t4", "qwen2.5-7b", 4.0, 16.0, 4096),
        ("nvidia-l4", "qwen2.5-7b", 4.0, 16.0, 4096),
        ("nvidia-l4", "qwen2.5-7b", 16.0, 16.0, 4096),
        ("nvidia-a100-40", "qwen2.5-7b", 16.0, 16.0, 4096),
        ("nvidia-a100-80", "qwen2.5-14b", 16.0, 16.0, 4096),
    ]
    records: list[InferenceRecord] = []
    for idx, (hw_key, model_key, w_bits, kv_bits, ctx) in enumerate(matrix):
        hw = get_hardware(hw_key)
        model = get_reference_model(model_key)
        est = estimate_roofline(hw, model, weight_bits=w_bits, kv_bits=kv_bits, context_len=ctx)
        records.append(
            InferenceRecord(
                run_id=f"roofline-{idx:02d}-{hw_key}-{model_key}-w{w_bits:g}kv{kv_bits:g}",
                timestamp_utc=utc_now_iso(),
                hardware=HardwareInfo(
                    device="simulated",
                    chip_or_gpu=hw.chip_or_gpu,
                    memory_gb=hw.memory_gb,
                    theoretical_bw_gbps=hw.theoretical_bw_gbps,
                    load_avg_1m=load_avg,
                    is_simulated=True,
                ),
                model=ModelInfo(
                    name=model.name,
                    params_m=model.params_m,
                    weight_bits=w_bits,
                    kv_bits=kv_bits,
                    backend="fake",
                ),
                config=RunConfig(
                    method="roofline",
                    context_len=ctx,
                    batch_size=1,
                    seed=42,
                    extra={
                        "arithmetic_intensity": round(est.arithmetic_intensity, 3),
                        "ridge_point": round(est.ridge_point, 2),
                        "regime": est.regime,
                        "total_kv_mb": round(bytes_to_mib(est.total_kv_bytes), 2),
                        "hardware_key": hw.key,
                    },
                ),
                latency=LatencyMetrics(
                    tpot_ms_p50=round(est.min_tpot_ms, 3),
                    decode_tok_s=round(est.max_decode_tok_s, 2),
                ),
                memory=MemoryMetrics(
                    weights_mb=round(bytes_to_mib(est.weight_bytes), 2),
                    kv_bytes_per_token=round(est.kv_bytes_per_token, 1),
                    peak_ram_mb=round(bytes_to_mib(est.weight_bytes + est.total_kv_bytes), 2),
                ),
            )
        )
    return records


def _generate_pareto_records() -> list[InferenceRecord]:
    hw_info = _sim_hardware_info("apple-m3")
    records: list[InferenceRecord] = []
    for idx, pt in enumerate(default_synthetic_candidates()):
        model_key = pt.label.split()[0]
        model = get_reference_model(model_key)
        records.append(
            InferenceRecord(
                run_id=f"pareto-sim-{idx:02d}-{model_key}-w{pt.weight_bits:g}kv{pt.kv_bits:g}",
                timestamp_utc=utc_now_iso(),
                hardware=hw_info,
                model=ModelInfo(
                    name=model.name,
                    params_m=model.params_m,
                    weight_bits=pt.weight_bits,
                    kv_bits=pt.kv_bits,
                    backend="fake",
                ),
                config=RunConfig(
                    method="pareto-synthetic",
                    context_len=4096,
                    batch_size=1,
                    seed=42,
                    extra={
                        "label": pt.label,
                        "quality_source": "illustrative-synthetic",
                        "ram_overhead_multiplier": 1.25,
                        "assumed_bw_efficiency": 0.72,
                    },
                ),
                quality=QualityMetrics(
                    suite="synthetic-placeholder",
                    metric="composite_score",
                    value=pt.quality,
                    n=0,
                ),
                latency=LatencyMetrics(
                    tpot_ms_p50=pt.tpot_ms,
                    decode_tok_s=round(1000.0 / pt.tpot_ms, 2) if pt.tpot_ms > 0 else None,
                ),
                memory=MemoryMetrics(
                    peak_ram_mb=pt.peak_ram_mb,
                ),
            )
        )
    return records


async def _run_simulated_sweep(
    *,
    closed_concurrencies: Sequence[int],
    open_rates: Sequence[float],
    num_requests: int,
    max_tokens: int,
    sla: SLATarget,
    time_scale: float = 1.0,
) -> list[InferenceRecord]:
    hw_info = _sim_hardware_info("apple-m3")
    arch = get_reference_model("qwen2.5-3b")
    records: list[InferenceRecord] = []

    for conc in closed_concurrencies:
        server_cfg = FakeServerConfig(
            model_name="qwen2.5-3b",
            weight_bits=4.0,
            kv_bits=16.0,
            bandwidth_gbps=100.0,
            bw_efficiency=0.72,
            prefill_tok_s=1200.0,
            max_concurrency=2,
            batch_contention_factor=0.18,
            time_scale=time_scale,
        )
        app = create_fake_app(server_cfg)
        transport = StreamingASGITransport(app=app)
        lt_cfg = LoadTestConfig(
            base_url="http://fake.local",
            model="qwen2.5-3b",
            mode="closed-loop",
            num_requests=num_requests,
            concurrency=conc,
            prompt_words=48,
            max_tokens=max_tokens,
            seed=42,
            sla=sla,
        )
        res = await run_load_test(lt_cfg, transport=transport)
        records.append(
            load_result_to_record(
                res,
                run_id=f"sim-closed-c{conc}",
                hardware=hw_info,
                model_name=arch.name,
                params_m=arch.params_m,
                weight_bits=4.0,
                kv_bits=16.0,
                backend="fake",
                context_len=48 + max_tokens,
                seed=42,
                arch_key="qwen2.5-3b",
                peak_ram_mb=round(process_rss_mb(), 2),
                extra={"server_max_concurrency": 2, "time_scale": time_scale},
            )
        )

    for rate in open_rates:
        server_cfg = FakeServerConfig(
            model_name="qwen2.5-3b",
            weight_bits=4.0,
            kv_bits=16.0,
            bandwidth_gbps=100.0,
            bw_efficiency=0.72,
            prefill_tok_s=1200.0,
            max_concurrency=2,
            batch_contention_factor=0.18,
            time_scale=time_scale,
        )
        app = create_fake_app(server_cfg)
        transport = StreamingASGITransport(app=app)
        lt_cfg = LoadTestConfig(
            base_url="http://fake.local",
            model="qwen2.5-3b",
            mode="open-loop",
            num_requests=num_requests,
            arrival_rate_rps=rate,
            prompt_words=48,
            max_tokens=max_tokens,
            seed=42,
            sla=sla,
        )
        res = await run_load_test(lt_cfg, transport=transport)
        records.append(
            load_result_to_record(
                res,
                run_id=f"sim-open-{rate:g}rps",
                hardware=hw_info,
                model_name=arch.name,
                params_m=arch.params_m,
                weight_bits=4.0,
                kv_bits=16.0,
                backend="fake",
                context_len=48 + max_tokens,
                seed=42,
                arch_key="qwen2.5-3b",
                peak_ram_mb=round(process_rss_mb(), 2),
                extra={"server_max_concurrency": 2, "time_scale": time_scale},
            )
        )

    return records


def _cmd_demo(args: argparse.Namespace) -> int:
    roofline = _generate_roofline_records()[:4]
    print("=== Roofline Preview (analytical) ===")
    print(format_roofline_table(roofline))
    print()

    sla = SLATarget(ttft_ms_max=150.0, tpot_ms_max=40.0)
    load_records = asyncio.run(
        _run_simulated_sweep(
            closed_concurrencies=[1, 4],
            open_rates=[4.0, 14.0],
            num_requests=args.requests,
            max_tokens=6,
            sla=sla,
            time_scale=args.time_scale,
        )
    )
    print("=== Simulated ASGI Load Test Preview (is_simulated=true) ===")
    print(format_loadtest_table(load_records))
    print()

    pareto_pts = default_synthetic_candidates()[:8]
    print("=== Pareto Preview (8 GB Envelope, synthetic quality) ===")
    print(format_pareto_table(pareto_pts, envelope_gb=8))
    return 0


def _cmd_results(args: argparse.Namespace) -> int:
    out_dir = Path(args.results_dir)
    docs_dir = Path(args.docs_dir)
    readme_path = Path(args.readme)

    roofline_records = _generate_roofline_records()
    write_jsonl(out_dir / "roofline.jsonl", roofline_records)

    sla = SLATarget(ttft_ms_max=150.0, tpot_ms_max=40.0)
    load_records = asyncio.run(
        _run_simulated_sweep(
            closed_concurrencies=[1, 2, 4, 8],
            open_rates=[2.0, 5.0, 8.0, 11.0, 15.0],
            num_requests=args.requests,
            max_tokens=6,
            sla=sla,
            time_scale=1.0,
        )
    )
    write_jsonl(out_dir / "loadtest_simulated.jsonl", load_records)

    pareto_records = _generate_pareto_records()
    write_jsonl(out_dir / "pareto_synthetic.jsonl", pareto_records)

    outputs = build_reports(results_dir=out_dir, docs_dir=docs_dir, readme_path=readme_path)
    print(f"Wrote {len(roofline_records)} roofline records -> {out_dir / 'roofline.jsonl'}")
    print(f"Wrote {len(load_records)} loadtest records -> {out_dir / 'loadtest_simulated.jsonl'}")
    print(f"Wrote {len(pareto_records)} pareto records -> {out_dir / 'pareto_synthetic.jsonl'}")
    for key, path in outputs.items():
        print(f"Updated {key}: {path}")
    return 0


def _cmd_roofline(args: argparse.Namespace) -> int:
    hw = get_hardware(args.hardware)
    model = get_reference_model(args.model)
    est = estimate_roofline(
        hw,
        model,
        weight_bits=args.weight_bits,
        kv_bits=args.kv_bits,
        context_len=args.context_len,
        batch_size=args.batch_size,
    )
    if args.json:
        print(json.dumps(est.__dict__, indent=2))
        return 0
    print(f"Hardware:            {hw.chip_or_gpu} ({hw.theoretical_bw_gbps:.0f} GB/s)")
    print(f"Model:               {model.name} (W{args.weight_bits:g}/KV{args.kv_bits:g})")
    print(f"Context / Batch:     {args.context_len} / {args.batch_size}")
    print(f"Weights:             {bytes_to_mib(est.weight_bytes):.1f} MiB")
    print(f"KV bytes/token:      {est.kv_bytes_per_token:.1f} B")
    print(f"Total KV cache:      {bytes_to_mib(est.total_kv_bytes):.1f} MiB")
    print(f"Min TPOT floor:      {est.min_tpot_ms:.2f} ms/tok")
    print(f"Max decode tok/s:    {est.max_decode_tok_s:.1f} tok/s")
    print(f"Arithmetic int.:     {est.arithmetic_intensity:.2f} FLOPs/byte")
    print(f"Ridge point:         {est.ridge_point:.1f} FLOPs/byte ({est.regime})")
    return 0


def _cmd_loadtest(args: argparse.Namespace) -> int:
    mode: LoadMode = args.mode
    transport: httpx.AsyncBaseTransport | None = None
    is_sim = False
    base_url = args.url

    if args.fake:
        is_sim = True
        base_url = "http://fake.local"
        app = create_fake_app(
            FakeServerConfig(
                model_name=args.model if args.model in REFERENCE_MODELS else "qwen2.5-3b",
                max_concurrency=args.server_concurrency,
                time_scale=args.time_scale,
            )
        )
        transport = StreamingASGITransport(app=app)

    sla = SLATarget(ttft_ms_max=args.sla_ttft_ms, tpot_ms_max=args.sla_tpot_ms)
    lt_cfg = LoadTestConfig(
        base_url=base_url,
        model=args.model,
        mode=mode,
        num_requests=args.requests,
        concurrency=args.concurrency,
        arrival_rate_rps=args.rate,
        prompt_words=args.prompt_words,
        max_tokens=args.max_tokens,
        seed=args.seed,
        sla=sla,
    )
    res = asyncio.run(run_load_test(lt_cfg, transport=transport))
    summary = {
        "mode": res.mode,
        "is_simulated": is_sim,
        "num_requests": res.num_requests,
        "succeeded": res.succeeded,
        "failed": res.failed,
        "throughput_rps": round(res.throughput_rps, 3),
        "goodput_rps": round(res.goodput_rps, 3),
        "sla_pass_rate_pct": round(res.sla_pass_rate_pct, 2),
        "ttft_ms_p50": round(res.ttft_ms_p50, 2) if res.ttft_ms_p50 is not None else None,
        "ttft_ms_p95": round(res.ttft_ms_p95, 2) if res.ttft_ms_p95 is not None else None,
        "tpot_ms_p50": round(res.tpot_ms_p50, 2) if res.tpot_ms_p50 is not None else None,
        "tpot_ms_p95": round(res.tpot_ms_p95, 2) if res.tpot_ms_p95 is not None else None,
        "queue_wait_ms_p95": (
            round(res.queue_wait_ms_p95, 2) if res.queue_wait_ms_p95 is not None else None
        ),
        "decode_tok_s": round(res.decode_tok_s, 2) if res.decode_tok_s is not None else None,
    }
    print(json.dumps(summary, indent=2))

    if args.out is not None:
        arch_key = args.model if args.model in REFERENCE_MODELS else None
        params_m = REFERENCE_MODELS[arch_key].params_m if arch_key else 1000.0
        hw = (
            _sim_hardware_info("apple-m3")
            if is_sim
            else HardwareInfo(
                device="cpu",
                chip_or_gpu="external-server",
                memory_gb=16.0,
                theoretical_bw_gbps=100.0,
                load_avg_1m=round(host_load_avg_1m(), 2),
                is_simulated=False,
            )
        )
        rec = load_result_to_record(
            res,
            run_id=f"cli-{mode}",
            hardware=hw,
            model_name=args.model,
            params_m=params_m,
            weight_bits=4.0,
            kv_bits=16.0,
            backend="fake" if is_sim else "ollama",
            context_len=args.prompt_words + args.max_tokens,
            seed=args.seed,
            arch_key=arch_key,
        )
        write_jsonl(Path(args.out), [rec])
    return 0


def _cmd_probe_agent_serve(args: argparse.Namespace) -> int:
    transport: httpx.AsyncBaseTransport | None = None
    url = args.url
    if args.fake:
        url = "http://fake.local"
        transport = httpx.ASGITransport(app=create_fake_app())
    stats = asyncio.run(probe_agent_serve(url, transport=transport))
    payload = stats.model_dump()
    payload["kv_pool_mb"] = round(stats.kv_pool_mb, 3)
    payload["kv_in_use_mb"] = round(stats.kv_in_use_mb, 3)
    payload["block_utilization_pct"] = round(stats.blocks.utilization_pct, 2)
    payload["prefix_cache_hit_pct"] = round(stats.prefix_cache_hit_pct, 2)
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_pareto(args: argparse.Namespace) -> int:
    if args.input is not None:
        records = read_jsonl(Path(args.input))
        points = points_from_records(records)
    else:
        points = default_synthetic_candidates()

    if args.json:
        classified = classify_pareto(points, envelope_gb=args.envelope_gb)
        rows = [
            {
                "label": c.point.label,
                "quality": c.point.quality,
                "peak_ram_mb": c.point.peak_ram_mb,
                "tpot_ms": c.point.tpot_ms,
                "fits_envelope": c.fits_envelope,
                "is_frontier": c.is_frontier,
                "dominated_by": c.dominated_by,
            }
            for c in classified
        ]
        print(json.dumps(rows, indent=2))
    else:
        print(format_pareto_table(points, envelope_gb=args.envelope_gb))
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    outputs = build_reports(
        results_dir=Path(args.results_dir),
        docs_dir=Path(args.docs_dir),
        readme_path=Path(args.readme),
    )
    for key, path in outputs.items():
        print(f"Updated {key}: {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-bench",
        description="Physics-grounded LLM inference benchmark and Pareto analyzer.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run a fast in-process simulated demo.")
    p_demo.add_argument("--requests", type=int, default=8)
    p_demo.add_argument("--time-scale", type=float, default=0.25)
    p_demo.set_defaults(func=_cmd_demo)

    p_res = sub.add_parser("results", help="Run full offline suite and regenerate reports.")
    p_res.add_argument("--requests", type=int, default=16)
    p_res.add_argument("--results-dir", default="results")
    p_res.add_argument("--docs-dir", default="docs")
    p_res.add_argument("--readme", default="README.md")
    p_res.set_defaults(func=_cmd_results)

    p_roof = sub.add_parser("roofline", help="Compute analytical roofline estimate.")
    p_roof.add_argument("--hardware", choices=sorted(HARDWARE_CATALOG), default="apple-m3")
    p_roof.add_argument("--model", choices=sorted(REFERENCE_MODELS), default="qwen2.5-7b")
    p_roof.add_argument("--weight-bits", type=float, default=4.0)
    p_roof.add_argument("--kv-bits", type=float, default=16.0)
    p_roof.add_argument("--context-len", type=int, default=4096)
    p_roof.add_argument("--batch-size", type=int, default=1)
    p_roof.add_argument("--json", action="store_true")
    p_roof.set_defaults(func=_cmd_roofline)

    p_lt = sub.add_parser("loadtest", help="Run closed-loop or open-loop SSE load test.")
    p_lt.add_argument("--url", default="http://127.0.0.1:8000")
    p_lt.add_argument("--fake", action="store_true", help="Use in-process simulated ASGI server.")
    p_lt.add_argument("--model", default="qwen2.5-3b")
    p_lt.add_argument("--mode", choices=["closed-loop", "open-loop"], default="open-loop")
    p_lt.add_argument("--requests", type=int, default=16)
    p_lt.add_argument("--concurrency", type=int, default=4)
    p_lt.add_argument("--rate", type=float, default=4.0)
    p_lt.add_argument("--prompt-words", type=int, default=48)
    p_lt.add_argument("--max-tokens", type=int, default=8)
    p_lt.add_argument("--sla-ttft-ms", type=float, default=150.0)
    p_lt.add_argument("--sla-tpot-ms", type=float, default=40.0)
    p_lt.add_argument("--server-concurrency", type=int, default=2)
    p_lt.add_argument("--time-scale", type=float, default=1.0)
    p_lt.add_argument("--seed", type=int, default=42)
    p_lt.add_argument("--out", default=None)
    p_lt.set_defaults(func=_cmd_loadtest)

    p_probe = sub.add_parser("probe-agent-serve", help="Probe agent-serve GET /stats JSON.")
    p_probe.add_argument("--url", default="http://127.0.0.1:8000")
    p_probe.add_argument("--fake", action="store_true")
    p_probe.set_defaults(func=_cmd_probe_agent_serve)

    p_par = sub.add_parser("pareto", help="Compute fixed-RAM Pareto frontier.")
    p_par.add_argument("--input", default=None, help="Optional inference-contract/v1 JSONL path.")
    p_par.add_argument("--envelope-gb", type=int, default=8)
    p_par.add_argument("--json", action="store_true")
    p_par.set_defaults(func=_cmd_pareto)

    p_rep = sub.add_parser("report", help="Regenerate RESULTS.md, SVGs, and README tables.")
    p_rep.add_argument("--results-dir", default="results")
    p_rep.add_argument("--docs-dir", default="docs")
    p_rep.add_argument("--readme", default="README.md")
    p_rep.set_defaults(func=_cmd_report)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
