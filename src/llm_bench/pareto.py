"""Fixed-RAM envelope Pareto frontier analysis for LLM inference configurations."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from llm_bench.contract import InferenceRecord

DEFAULT_RAM_ENVELOPES_GB: tuple[int, ...] = (4, 8, 12, 24)


@dataclass(frozen=True)
class ParetoPoint:
    """Single candidate point in ``(quality ↑, peak_ram_mb ↓, tpot_ms ↓)`` space."""

    label: str
    quality: float
    peak_ram_mb: float
    tpot_ms: float
    weight_bits: float = 16.0
    kv_bits: float = 16.0
    is_simulated: bool = True


@dataclass(frozen=True)
class ClassifiedPoint:
    """Pareto classification result for one candidate within a RAM envelope."""

    point: ParetoPoint
    envelope_gb: int
    fits_envelope: bool
    is_frontier: bool
    dominated_by: str | None = None


def dominates(candidate: ParetoPoint, other: ParetoPoint) -> bool:
    """Return True iff ``candidate`` dominates ``other``.

    Objectives: maximize ``quality``, minimize ``peak_ram_mb``, minimize ``tpot_ms``.
    """
    no_worse = (
        candidate.quality >= other.quality
        and candidate.peak_ram_mb <= other.peak_ram_mb
        and candidate.tpot_ms <= other.tpot_ms
    )
    strictly_better = (
        candidate.quality > other.quality
        or candidate.peak_ram_mb < other.peak_ram_mb
        or candidate.tpot_ms < other.tpot_ms
    )
    return no_worse and strictly_better


def classify_pareto(
    points: Sequence[ParetoPoint],
    *,
    envelope_gb: int | None = None,
) -> list[ClassifiedPoint]:
    """Classify points as Pareto-optimal or dominated inside an optional RAM envelope.

    When ``envelope_gb`` is set, points exceeding ``envelope_gb * 1024`` MiB are
    marked ``fits_envelope=False`` and excluded from the frontier.
    """
    cap_mb = (envelope_gb * 1024.0) if envelope_gb is not None else float("inf")
    env_label = envelope_gb if envelope_gb is not None else 0

    eligible = [p for p in points if p.peak_ram_mb <= cap_mb]
    dominated_map: dict[int, str] = {}

    for idx, p in enumerate(eligible):
        for jdx, q in enumerate(eligible):
            if idx == jdx:
                continue
            if dominates(q, p):
                dominated_map[id(p)] = q.label
                break

    classified: list[ClassifiedPoint] = []
    for p in points:
        fits = p.peak_ram_mb <= cap_mb
        if not fits:
            classified.append(
                ClassifiedPoint(
                    point=p,
                    envelope_gb=env_label,
                    fits_envelope=False,
                    is_frontier=False,
                    dominated_by=None,
                )
            )
        elif id(p) in dominated_map:
            classified.append(
                ClassifiedPoint(
                    point=p,
                    envelope_gb=env_label,
                    fits_envelope=True,
                    is_frontier=False,
                    dominated_by=dominated_map[id(p)],
                )
            )
        else:
            classified.append(
                ClassifiedPoint(
                    point=p,
                    envelope_gb=env_label,
                    fits_envelope=True,
                    is_frontier=True,
                    dominated_by=None,
                )
            )

    # Sort deterministically: frontier first, then descending quality, ascending tpot/ram.
    classified.sort(
        key=lambda c: (
            not c.fits_envelope,
            not c.is_frontier,
            -c.point.quality,
            c.point.tpot_ms,
            c.point.peak_ram_mb,
            c.point.label,
        )
    )
    return classified


def pareto_by_envelopes(
    points: Sequence[ParetoPoint],
    envelopes_gb: Sequence[int] = DEFAULT_RAM_ENVELOPES_GB,
) -> dict[int, list[ClassifiedPoint]]:
    """Compute Pareto classifications across multiple fixed-RAM envelopes."""
    return {env: classify_pareto(points, envelope_gb=env) for env in envelopes_gb}


def points_from_records(records: Sequence[InferenceRecord]) -> list[ParetoPoint]:
    """Extract Pareto points from contract records that carry quality, RAM, and TPOT."""
    out: list[ParetoPoint] = []
    for rec in records:
        if rec.quality is None or rec.memory is None or rec.latency is None:
            continue
        if rec.memory.peak_ram_mb is None or rec.latency.tpot_ms_p50 is None:
            continue
        out.append(
            ParetoPoint(
                label=f"{rec.model.name} W{rec.model.weight_bits:g}/KV{rec.model.kv_bits:g}",
                quality=rec.quality.value,
                peak_ram_mb=rec.memory.peak_ram_mb,
                tpot_ms=rec.latency.tpot_ms_p50,
                weight_bits=rec.model.weight_bits,
                kv_bits=rec.model.kv_bits,
                is_simulated=rec.hardware.is_simulated,
            )
        )
    return out


def default_synthetic_candidates() -> list[ParetoPoint]:
    """Return clearly labeled physics-derived illustrative configs for Pareto demos.

    RAM and TPOT values are computed from Apple M3 (100 GB/s) roofline equations at
    context_len=4096 with 25% runtime/activation overhead. Quality scores are
    illustrative placeholders (labeled ``is_simulated=True``) until real eval records
    from ``llm-quantization-lab`` and ``llm-kv-cache-compression`` are merged.
    """
    from llm_bench.physics import bytes_to_mib, estimate_roofline, get_hardware, get_reference_model

    hw = get_hardware("apple-m3")
    specs: list[tuple[str, str, float, float, float]] = [
        # (label, model_key, weight_bits, kv_bits, illustrative_quality)
        ("llama-3.2-1b W4/KV4", "llama-3.2-1b", 4.0, 4.0, 0.56),
        ("llama-3.2-1b W4/KV16", "llama-3.2-1b", 4.0, 16.0, 0.58),
        ("llama-3.2-1b W8/KV16", "llama-3.2-1b", 8.0, 16.0, 0.59),
        ("qwen2.5-3b W4/KV4", "qwen2.5-3b", 4.0, 4.0, 0.71),
        ("qwen2.5-3b W4/KV8", "qwen2.5-3b", 4.0, 8.0, 0.72),
        ("qwen2.5-3b W4/KV16", "qwen2.5-3b", 4.0, 16.0, 0.73),
        ("qwen2.5-3b W8/KV16", "qwen2.5-3b", 8.0, 16.0, 0.74),
        ("qwen2.5-3b W16/KV16", "qwen2.5-3b", 16.0, 16.0, 0.74),
        ("llama-3.2-3b W4/KV16", "llama-3.2-3b", 4.0, 16.0, 0.70),
        ("qwen2.5-7b W4/KV4", "qwen2.5-7b", 4.0, 4.0, 0.82),
        ("qwen2.5-7b W4/KV8", "qwen2.5-7b", 4.0, 8.0, 0.83),
        ("qwen2.5-7b W4/KV16", "qwen2.5-7b", 4.0, 16.0, 0.84),
        ("qwen2.5-7b W8/KV16", "qwen2.5-7b", 8.0, 16.0, 0.85),
        ("qwen2.5-14b W4/KV4", "qwen2.5-14b", 4.0, 4.0, 0.89),
        ("qwen2.5-14b W4/KV16", "qwen2.5-14b", 4.0, 16.0, 0.90),
    ]
    points: list[ParetoPoint] = []
    for label, model_key, w_bits, kv_bits, qual in specs:
        model = get_reference_model(model_key)
        est = estimate_roofline(
            hw,
            model,
            weight_bits=w_bits,
            kv_bits=kv_bits,
            context_len=4096,
            batch_size=1,
        )
        ram_mb = bytes_to_mib(est.weight_bytes + est.total_kv_bytes) * 1.25
        # Assume 72% achieved bandwidth for realistic roofline-scaled TPOT.
        tpot_ms = est.min_tpot_ms / 0.72
        points.append(
            ParetoPoint(
                label=label,
                quality=qual,
                peak_ram_mb=round(ram_mb, 1),
                tpot_ms=round(tpot_ms, 2),
                weight_bits=w_bits,
                kv_bits=kv_bits,
                is_simulated=True,
            )
        )
    return points
