"""Tests for the frozen ``inference-contract/v1`` schema."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from llm_bench.contract import (
    HardwareInfo,
    InferenceRecord,
    LatencyMetrics,
    MemoryMetrics,
    ModelInfo,
    QualityMetrics,
    RunConfig,
    append_jsonl,
    read_jsonl,
    utc_now_iso,
    write_jsonl,
)


def _sample_record(run_id: str = "r1") -> InferenceRecord:
    return InferenceRecord(
        run_id=run_id,
        timestamp_utc=utc_now_iso(),
        hardware=HardwareInfo(
            device="mps",
            chip_or_gpu="Apple M3",
            memory_gb=16.0,
            theoretical_bw_gbps=100.0,
            load_avg_1m=1.2,
            is_simulated=False,
        ),
        model=ModelInfo(
            name="qwen2.5-7b",
            params_m=7616.0,
            weight_bits=4.0,
            kv_bits=16.0,
            backend="mlx-lm",
        ),
        config=RunConfig(
            method="open-loop",
            calibration_source=None,
            context_len=4096,
            batch_size=1,
            seed=42,
            extra={"note": "unit-test"},
        ),
        quality=QualityMetrics(
            suite="json-tool",
            metric="json_valid_rate",
            value=0.95,
            ci_low=0.90,
            ci_high=0.99,
            n=100,
            json_valid_rate=0.95,
            tool_arg_exact_rate=0.88,
        ),
        latency=LatencyMetrics(
            ttft_ms_p50=120.0,
            ttft_ms_p95=210.0,
            tpot_ms_p50=38.0,
            tpot_ms_p95=45.0,
            prefill_tok_s=450.0,
            decode_tok_s=26.3,
            goodput_rps=2.5,
        ),
        memory=MemoryMetrics(
            peak_ram_mb=5120.0,
            weights_mb=3631.6,
            kv_bytes_per_token=57344.0,
            achieved_bw_gbps=78.4,
            bw_utilization_pct=78.4,
        ),
    )


def test_contract_defaults_and_roundtrip(tmp_path: Path) -> None:
    rec = _sample_record("roundtrip-1")
    assert rec.schema_version == "inference-contract/v1"
    assert rec.repo == "llm-inference-benchmark"

    out = tmp_path / "records.jsonl"
    write_jsonl(out, [rec])
    append_jsonl(out, _sample_record("roundtrip-2"))
    loaded = read_jsonl(out)
    assert len(loaded) == 2
    assert loaded[0].run_id == "roundtrip-1"
    assert loaded[1].run_id == "roundtrip-2"
    assert loaded[0].quality is not None
    assert loaded[0].quality.tool_arg_exact_rate == 0.88


def test_contract_forbids_extra_fields() -> None:
    rec = _sample_record()
    payload = rec.model_dump()
    payload["unexpected"] = 123
    with pytest.raises(ValidationError):
        InferenceRecord.model_validate(payload)


def test_contract_rejects_naive_timestamp() -> None:
    rec = _sample_record()
    payload = rec.model_dump()
    payload["timestamp_utc"] = "2026-12-25T12:00:00"
    with pytest.raises(ValidationError):
        InferenceRecord.model_validate(payload)


def test_contract_rejects_wrong_schema_version() -> None:
    rec = _sample_record()
    payload = rec.model_dump()
    payload["schema_version"] = "inference-contract/v2"
    with pytest.raises(ValidationError):
        InferenceRecord.model_validate(payload)
