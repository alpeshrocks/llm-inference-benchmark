"""Roofline physics, memory footprint, and bandwidth-utilization calculations."""

from __future__ import annotations

from dataclasses import dataclass

BYTES_PER_GB = 1_000_000_000.0
BYTES_PER_MIB = 1024.0 * 1024.0
GIGA = 1_000_000_000.0
TERA = 1_000_000_000_000.0


@dataclass(frozen=True)
class HardwareSpec:
    """Published memory capacity, peak bandwidth, and dense compute for a chip."""

    key: str
    chip_or_gpu: str
    device: str
    memory_gb: float
    theoretical_bw_gbps: float
    peak_fp16_tflops: float


@dataclass(frozen=True)
class ModelArchSpec:
    """Architectural dimensions needed for exact KV cache sizing."""

    name: str
    params_m: float
    num_layers: int
    num_kv_heads: int
    head_dim: int


@dataclass(frozen=True)
class RooflineEstimate:
    """First-principles memory-bound decode and roofline summary."""

    hardware_key: str
    model_name: str
    weight_bits: float
    kv_bits: float
    context_len: int
    batch_size: int
    weight_bytes: float
    kv_bytes_per_token: float
    total_kv_bytes: float
    bytes_read_per_step: float
    min_tpot_ms: float
    max_decode_tok_s: float
    arithmetic_intensity: float
    ridge_point: float
    regime: str


HARDWARE_CATALOG: dict[str, HardwareSpec] = {
    "apple-m3": HardwareSpec(
        key="apple-m3",
        chip_or_gpu="Apple M3 (16 GB unified)",
        device="mps",
        memory_gb=16.0,
        theoretical_bw_gbps=100.0,
        peak_fp16_tflops=7.1,
    ),
    "apple-m3-pro": HardwareSpec(
        key="apple-m3-pro",
        chip_or_gpu="Apple M3 Pro",
        device="mps",
        memory_gb=18.0,
        theoretical_bw_gbps=150.0,
        peak_fp16_tflops=13.5,
    ),
    "apple-m3-max": HardwareSpec(
        key="apple-m3-max",
        chip_or_gpu="Apple M3 Max",
        device="mps",
        memory_gb=36.0,
        theoretical_bw_gbps=400.0,
        peak_fp16_tflops=28.4,
    ),
    "nvidia-t4": HardwareSpec(
        key="nvidia-t4",
        chip_or_gpu="NVIDIA T4 (16 GB GDDR6)",
        device="cuda",
        memory_gb=16.0,
        theoretical_bw_gbps=320.0,
        peak_fp16_tflops=65.0,
    ),
    "nvidia-l4": HardwareSpec(
        key="nvidia-l4",
        chip_or_gpu="NVIDIA L4 (24 GB GDDR6)",
        device="cuda",
        memory_gb=24.0,
        theoretical_bw_gbps=300.0,
        peak_fp16_tflops=121.0,
    ),
    "nvidia-a100-40": HardwareSpec(
        key="nvidia-a100-40",
        chip_or_gpu="NVIDIA A100-SXM4-40GB",
        device="cuda",
        memory_gb=40.0,
        theoretical_bw_gbps=1555.0,
        peak_fp16_tflops=312.0,
    ),
    "nvidia-a100-80": HardwareSpec(
        key="nvidia-a100-80",
        chip_or_gpu="NVIDIA A100-SXM4-80GB",
        device="cuda",
        memory_gb=80.0,
        theoretical_bw_gbps=2039.0,
        peak_fp16_tflops=312.0,
    ),
}

# Reference model geometries (GQA shapes follow published architecture configs).
REFERENCE_MODELS: dict[str, ModelArchSpec] = {
    "llama-3.2-1b": ModelArchSpec(
        name="llama-3.2-1b",
        params_m=1235.0,
        num_layers=16,
        num_kv_heads=8,
        head_dim=64,
    ),
    "llama-3.2-3b": ModelArchSpec(
        name="llama-3.2-3b",
        params_m=3213.0,
        num_layers=28,
        num_kv_heads=8,
        head_dim=128,
    ),
    "qwen2.5-3b": ModelArchSpec(
        name="qwen2.5-3b",
        params_m=3086.0,
        num_layers=36,
        num_kv_heads=2,
        head_dim=128,
    ),
    "qwen2.5-7b": ModelArchSpec(
        name="qwen2.5-7b",
        params_m=7616.0,
        num_layers=28,
        num_kv_heads=4,
        head_dim=128,
    ),
    "qwen2.5-14b": ModelArchSpec(
        name="qwen2.5-14b",
        params_m=14770.0,
        num_layers=48,
        num_kv_heads=8,
        head_dim=128,
    ),
}


def get_hardware(key: str) -> HardwareSpec:
    """Look up a hardware profile by catalog key."""
    if key not in HARDWARE_CATALOG:
        known = ", ".join(sorted(HARDWARE_CATALOG))
        raise KeyError(f"Unknown hardware key {key!r}. Known keys: {known}")
    return HARDWARE_CATALOG[key]


def get_reference_model(name: str) -> ModelArchSpec:
    """Look up a reference model geometry by key."""
    if name not in REFERENCE_MODELS:
        known = ", ".join(sorted(REFERENCE_MODELS))
        raise KeyError(f"Unknown model key {name!r}. Known keys: {known}")
    return REFERENCE_MODELS[name]


def weight_bytes(params_m: float, weight_bits: float) -> float:
    """Compute stored weight footprint in bytes.

    Args:
        params_m: Parameter count in millions (1e6 parameters).
        weight_bits: Effective average bits per parameter (including scales).
    """
    if params_m <= 0 or weight_bits <= 0:
        raise ValueError("params_m and weight_bits must be positive")
    return params_m * 1_000_000.0 * (weight_bits / 8.0)


def kv_bytes_per_token(
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    kv_bits: float,
    overhead_bytes_per_tensor: float = 0.0,
) -> float:
    """Compute KV cache bytes stored per sequence token across all layers.

    Both keys and values are stored per layer: ``2 * L * H_kv * d * kv_bits / 8``.
    Optional ``overhead_bytes_per_tensor`` accounts for quantization scale/zero-point
    metadata amortized per token.
    """
    if num_layers <= 0 or num_kv_heads <= 0 or head_dim <= 0 or kv_bits <= 0:
        raise ValueError("KV dimensions and kv_bits must be positive")
    if overhead_bytes_per_tensor < 0:
        raise ValueError("overhead_bytes_per_tensor must be non-negative")
    raw = 2.0 * num_layers * num_kv_heads * head_dim * (kv_bits / 8.0)
    return raw + (2.0 * num_layers * overhead_bytes_per_tensor)


def total_kv_bytes(
    bytes_per_token: float,
    context_len: int,
    batch_size: int = 1,
) -> float:
    """Compute total KV cache bytes read for a batch at the given context length."""
    if bytes_per_token < 0 or context_len <= 0 or batch_size <= 0:
        raise ValueError("bytes_per_token must be >= 0 and context_len/batch_size must be > 0")
    return bytes_per_token * context_len * batch_size


def min_tpot_ms(
    w_bytes: float,
    kv_bytes: float,
    bandwidth_gbps: float,
) -> float:
    """Compute theoretical lower bound on time per output token (ms).

    ``TPOT_min_ms = (weight_bytes + kv_bytes) / (bandwidth_gbps * 1e9) * 1000``.
    """
    if w_bytes < 0 or kv_bytes < 0 or bandwidth_gbps <= 0:
        raise ValueError("byte counts must be >= 0 and bandwidth_gbps must be > 0")
    seconds = (w_bytes + kv_bytes) / (bandwidth_gbps * BYTES_PER_GB)
    return seconds * 1000.0


def achieved_bandwidth_gbps(
    w_bytes: float,
    kv_bytes: float,
    tpot_ms: float,
) -> float:
    """Compute effective achieved memory bandwidth (GB/s) from measured TPOT."""
    if w_bytes < 0 or kv_bytes < 0 or tpot_ms <= 0:
        raise ValueError("byte counts must be >= 0 and tpot_ms must be > 0")
    return (w_bytes + kv_bytes) / (tpot_ms / 1000.0) / BYTES_PER_GB


def bandwidth_utilization_pct(achieved_gbps: float, theoretical_gbps: float) -> float:
    """Compute percentage of theoretical peak memory bandwidth achieved."""
    if achieved_gbps < 0 or theoretical_gbps <= 0:
        raise ValueError("achieved_gbps must be >= 0 and theoretical_gbps must be > 0")
    return (achieved_gbps / theoretical_gbps) * 100.0


def decode_arithmetic_intensity(
    params_m: float,
    w_bytes: float,
    kv_bytes: float,
    batch_size: int = 1,
) -> float:
    """Estimate decode-step arithmetic intensity (FLOPs per byte moved).

    Each generated token performs ~2 * params FLOPs per sequence item while
    reading weights once per batch plus all active KV entries.
    """
    if params_m <= 0 or batch_size <= 0:
        raise ValueError("params_m and batch_size must be positive")
    total_bytes = w_bytes + kv_bytes
    if total_bytes <= 0:
        raise ValueError("total bytes must be positive")
    flops = 2.0 * params_m * 1_000_000.0 * batch_size
    return flops / total_bytes


def ridge_point_flops_per_byte(peak_fp16_tflops: float, theoretical_bw_gbps: float) -> float:
    """Compute the roofline ridge point (FLOPs/byte) separating memory and compute bounds."""
    if peak_fp16_tflops <= 0 or theoretical_bw_gbps <= 0:
        raise ValueError("peak_fp16_tflops and theoretical_bw_gbps must be positive")
    return (peak_fp16_tflops * TERA) / (theoretical_bw_gbps * BYTES_PER_GB)


def estimate_roofline(
    hardware: HardwareSpec,
    model: ModelArchSpec,
    weight_bits: float,
    kv_bits: float,
    context_len: int,
    batch_size: int = 1,
) -> RooflineEstimate:
    """Compute a complete memory-roofline estimate for a hardware/model pair."""
    w_bytes = weight_bytes(model.params_m, weight_bits)
    kv_bpt = kv_bytes_per_token(model.num_layers, model.num_kv_heads, model.head_dim, kv_bits)
    kv_total = total_kv_bytes(kv_bpt, context_len, batch_size)
    tpot_floor = min_tpot_ms(w_bytes, kv_total, hardware.theoretical_bw_gbps)
    max_tok_s = (batch_size * 1000.0 / tpot_floor) if tpot_floor > 0 else 0.0
    ai = decode_arithmetic_intensity(model.params_m, w_bytes, kv_total, batch_size)
    ridge = ridge_point_flops_per_byte(hardware.peak_fp16_tflops, hardware.theoretical_bw_gbps)
    regime = "memory-bound" if ai < ridge else "compute-bound"
    return RooflineEstimate(
        hardware_key=hardware.key,
        model_name=model.name,
        weight_bits=weight_bits,
        kv_bits=kv_bits,
        context_len=context_len,
        batch_size=batch_size,
        weight_bytes=w_bytes,
        kv_bytes_per_token=kv_bpt,
        total_kv_bytes=kv_total,
        bytes_read_per_step=w_bytes + kv_total,
        min_tpot_ms=tpot_floor,
        max_decode_tok_s=max_tok_s,
        arithmetic_intensity=ai,
        ridge_point=ridge,
        regime=regime,
    )


def bytes_to_mib(value_bytes: float) -> float:
    """Convert raw bytes to MiB (1024^2 bytes)."""
    return value_bytes / BYTES_PER_MIB
