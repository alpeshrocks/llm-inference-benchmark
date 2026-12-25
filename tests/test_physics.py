"""Tests for roofline physics, KV cache math, and ridge-point helpers."""

from __future__ import annotations

import pytest

from llm_bench.physics import (
    HARDWARE_CATALOG,
    achieved_bandwidth_gbps,
    bandwidth_utilization_pct,
    decode_arithmetic_intensity,
    estimate_roofline,
    get_hardware,
    get_reference_model,
    kv_bytes_per_token,
    min_tpot_ms,
    ridge_point_flops_per_byte,
    total_kv_bytes,
    weight_bytes,
)


def test_hardware_catalog_specs() -> None:
    assert HARDWARE_CATALOG["apple-m3"].theoretical_bw_gbps == 100.0
    assert HARDWARE_CATALOG["apple-m3"].memory_gb == 16.0
    assert HARDWARE_CATALOG["apple-m3-pro"].theoretical_bw_gbps == 150.0
    assert HARDWARE_CATALOG["apple-m3-max"].theoretical_bw_gbps == 400.0
    assert HARDWARE_CATALOG["nvidia-t4"].theoretical_bw_gbps == 320.0
    assert HARDWARE_CATALOG["nvidia-l4"].theoretical_bw_gbps == 300.0
    assert HARDWARE_CATALOG["nvidia-a100-40"].theoretical_bw_gbps == 1555.0
    assert HARDWARE_CATALOG["nvidia-a100-80"].theoretical_bw_gbps == 2039.0


def test_weight_and_kv_bytes_exact() -> None:
    # 7000M params at 4 bits = 3.5e9 bytes.
    assert weight_bytes(7000.0, 4.0) == pytest.approx(3_500_000_000.0)
    # 28 layers, 4 kv heads, head_dim 128, fp16 (16 bits = 2 bytes): 2*28*4*128*2 = 57344
    bpt = kv_bytes_per_token(num_layers=28, num_kv_heads=4, head_dim=128, kv_bits=16.0)
    assert bpt == pytest.approx(57_344.0)
    assert total_kv_bytes(bpt, context_len=4096, batch_size=2) == pytest.approx(57_344.0 * 4096 * 2)


def test_min_tpot_and_achieved_bandwidth_roundtrip() -> None:
    w_b = weight_bytes(3000.0, 4.0)  # 1.5 GB
    kv_b = 500_000_000.0  # 0.5 GB
    tpot = min_tpot_ms(w_b, kv_b, bandwidth_gbps=100.0)
    assert tpot == pytest.approx(20.0)
    achieved = achieved_bandwidth_gbps(w_b, kv_b, tpot_ms=25.0)
    assert achieved == pytest.approx(80.0)
    assert bandwidth_utilization_pct(achieved, 100.0) == pytest.approx(80.0)


def test_ridge_point_and_regime_classification() -> None:
    hw_m3 = get_hardware("apple-m3")
    hw_l4 = get_hardware("nvidia-l4")
    model = get_reference_model("qwen2.5-7b")

    ridge_m3 = ridge_point_flops_per_byte(hw_m3.peak_fp16_tflops, hw_m3.theoretical_bw_gbps)
    ridge_l4 = ridge_point_flops_per_byte(hw_l4.peak_fp16_tflops, hw_l4.theoretical_bw_gbps)
    assert ridge_m3 == pytest.approx(71.0)
    assert ridge_l4 == pytest.approx(403.333333, rel=1e-4)

    # Batch=1 Q4 decode is deeply memory-bound.
    est_b1 = estimate_roofline(hw_m3, model, weight_bits=4.0, kv_bits=16.0, context_len=2048)
    assert est_b1.regime == "memory-bound"
    assert est_b1.arithmetic_intensity < est_b1.ridge_point

    # Very large batch pushes arithmetic intensity above M3 ridge point.
    ai_large = decode_arithmetic_intensity(model.params_m, est_b1.weight_bytes, 0.0, batch_size=64)
    assert ai_large > ridge_m3


def test_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError):
        weight_bytes(-1.0, 4.0)
    with pytest.raises(ValueError):
        min_tpot_ms(100.0, 0.0, 0.0)
    with pytest.raises(KeyError):
        get_hardware("unknown-chip")
