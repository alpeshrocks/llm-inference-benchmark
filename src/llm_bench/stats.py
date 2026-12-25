"""Statistical summaries, drift detection, and host telemetry helpers."""

from __future__ import annotations

import importlib
import os
import resource
import sys
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BootstrapCI:
    """Point estimate and non-parametric percentile bootstrap confidence interval."""

    mean: float
    ci_low: float
    ci_high: float
    n: int
    n_resamples: int
    confidence: float


@dataclass(frozen=True)
class DriftReport:
    """Linear trend summary across sustained benchmark windows."""

    slope_per_sample: float
    intercept: float
    pct_change_total: float
    r_squared: float
    is_drifting: bool
    direction: str


def percentile(values: Sequence[float], q: float) -> float:
    """Compute a linear-interpolated percentile in ``[0, 100]``."""
    if not values:
        raise ValueError("values must be non-empty")
    if not (0.0 <= q <= 100.0):
        raise ValueError("q must lie in [0, 100]")
    arr = np.asarray(values, dtype=np.float64)
    return float(np.percentile(arr, q, method="linear"))


def bootstrap_ci(
    values: Sequence[float],
    *,
    confidence: float = 0.95,
    n_resamples: int = 2000,
    seed: int = 42,
) -> BootstrapCI:
    """Compute a deterministic percentile bootstrap CI for the sample mean."""
    if not values:
        raise ValueError("values must be non-empty")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must lie strictly between 0 and 1")
    if n_resamples < 10:
        raise ValueError("n_resamples must be at least 10")

    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    point = float(np.mean(arr))
    if n == 1:
        return BootstrapCI(
            mean=point,
            ci_low=point,
            ci_high=point,
            n=1,
            n_resamples=n_resamples,
            confidence=confidence,
        )

    rng = np.random.default_rng(seed)
    # Chunk resampling to keep peak RAM bounded even for large sample sizes.
    chunk = 500
    means: list[np.ndarray] = []
    remaining = n_resamples
    while remaining > 0:
        batch = min(chunk, remaining)
        idx = rng.integers(0, n, size=(batch, n))
        means.append(np.mean(arr[idx], axis=1))
        remaining -= batch
    boot_means = np.concatenate(means)
    alpha = (1.0 - confidence) / 2.0
    low = float(np.quantile(boot_means, alpha))
    high = float(np.quantile(boot_means, 1.0 - alpha))
    return BootstrapCI(
        mean=point,
        ci_low=low,
        ci_high=high,
        n=n,
        n_resamples=n_resamples,
        confidence=confidence,
    )


def detect_linear_drift(
    series: Sequence[float],
    *,
    pct_threshold: float = 5.0,
    min_r_squared: float = 0.5,
) -> DriftReport:
    """Detect thermal throttling or progressive slowdown via OLS slope.

    Args:
        series: Ordered latency or throughput observations across a sustained run.
        pct_threshold: Minimum absolute percent change from fitted start to end to flag drift.
        min_r_squared: Minimum coefficient of determination to treat slope as systematic.
    """
    if len(series) < 3:
        raise ValueError("series must contain at least 3 samples for drift detection")
    y = np.asarray(series, dtype=np.float64)
    x = np.arange(len(y), dtype=np.float64)
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    dx = x - x_mean
    dy = y - y_mean
    denom = float(np.dot(dx, dx))
    slope = float(np.dot(dx, dy) / denom) if denom > 0 else 0.0
    intercept = y_mean - slope * x_mean

    y_hat = intercept + slope * x
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum(dy**2))
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0

    start = intercept
    end = intercept + slope * (len(y) - 1)
    pct_change = 0.0 if abs(start) < 1e-12 else ((end - start) / abs(start)) * 100.0

    is_drifting = abs(pct_change) >= pct_threshold and r_squared >= min_r_squared
    if not is_drifting:
        direction = "stable"
    elif slope > 0:
        direction = "increasing"
    else:
        direction = "decreasing"

    return DriftReport(
        slope_per_sample=slope,
        intercept=intercept,
        pct_change_total=pct_change,
        r_squared=r_squared,
        is_drifting=is_drifting,
        direction=direction,
    )


def host_load_avg_1m() -> float:
    """Return the host 1-minute load average, falling back to 0.0 if unavailable."""
    try:
        return float(os.getloadavg()[0])
    except (AttributeError, OSError):
        return 0.0


def process_rss_mb() -> float:
    """Return peak/current process RSS in MiB using stdlib (with psutil fallback)."""
    try:
        psutil = importlib.import_module("psutil")
        return float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0)
    except Exception:
        rss_raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        # macOS reports ru_maxrss in bytes; Linux reports KiB.
        if sys.platform == "darwin":
            return rss_raw / (1024.0 * 1024.0)
        return rss_raw / 1024.0
