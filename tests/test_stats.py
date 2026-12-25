"""Tests for bootstrap CI, percentiles, drift detection, and host readers."""

from __future__ import annotations

import pytest

from llm_bench.stats import (
    bootstrap_ci,
    detect_linear_drift,
    host_load_avg_1m,
    percentile,
    process_rss_mb,
)


def test_percentile_basic() -> None:
    assert percentile([10.0, 20.0, 30.0, 40.0, 50.0], 50.0) == pytest.approx(30.0)
    assert percentile([10.0, 20.0, 30.0, 40.0, 50.0], 0.0) == pytest.approx(10.0)
    assert percentile([10.0, 20.0, 30.0, 40.0, 50.0], 100.0) == pytest.approx(50.0)


def test_bootstrap_ci_deterministic_and_brackets_mean() -> None:
    data = [10.0, 12.0, 11.0, 13.0, 14.0, 12.5, 11.5, 12.0]
    a = bootstrap_ci(data, seed=123, n_resamples=1000)
    b = bootstrap_ci(data, seed=123, n_resamples=1000)
    assert a == b
    assert a.ci_low <= a.mean <= a.ci_high
    assert a.n == len(data)


def test_drift_detection_flags_thermal_slowdown() -> None:
    rising = [50.0 + 2.5 * i for i in range(20)]
    report = detect_linear_drift(rising)
    assert report.is_drifting is True
    assert report.direction == "increasing"
    assert report.r_squared == pytest.approx(1.0)
    assert report.pct_change_total > 50.0

    flat = [50.0, 50.4, 49.8, 50.2, 50.1, 49.9, 50.0, 50.3]
    flat_report = detect_linear_drift(flat)
    assert flat_report.is_drifting is False
    assert flat_report.direction == "stable"


def test_host_readers_return_non_negative() -> None:
    assert host_load_avg_1m() >= 0.0
    assert process_rss_mb() > 0.0
