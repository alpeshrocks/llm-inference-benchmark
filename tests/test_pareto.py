"""Unit and Hypothesis property tests for fixed-RAM Pareto frontier classification."""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from llm_bench.pareto import (
    ParetoPoint,
    classify_pareto,
    default_synthetic_candidates,
    dominates,
    pareto_by_envelopes,
)


def test_dominance_and_envelope_filtering() -> None:
    fast_good = ParetoPoint("a", quality=0.85, peak_ram_mb=3000.0, tpot_ms=20.0)
    slow_worse = ParetoPoint("b", quality=0.80, peak_ram_mb=3500.0, tpot_ms=30.0)
    too_big = ParetoPoint("c", quality=0.95, peak_ram_mb=10000.0, tpot_ms=15.0)

    assert dominates(fast_good, slow_worse) is True
    assert dominates(slow_worse, fast_good) is False

    classified = {
        c.point.label: c for c in classify_pareto([fast_good, slow_worse, too_big], envelope_gb=8)
    }
    assert classified["a"].is_frontier is True
    assert classified["b"].is_frontier is False
    assert classified["b"].dominated_by == "a"
    assert classified["c"].fits_envelope is False
    assert classified["c"].is_frontier is False


def test_pareto_envelopes_on_default_candidates() -> None:
    pts = default_synthetic_candidates()
    by_env = pareto_by_envelopes(pts, (4, 8, 12, 24))
    assert set(by_env) == {4, 8, 12, 24}
    for env_gb, items in by_env.items():
        fitting = [c for c in items if c.fits_envelope]
        assert all(c.point.peak_ram_mb <= env_gb * 1024.0 for c in fitting)
        frontier = [c for c in fitting if c.is_frontier]
        assert len(frontier) >= 1


@given(
    st.lists(
        st.tuples(
            st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
            st.floats(min_value=100.0, max_value=24000.0, allow_nan=False, allow_infinity=False),
            st.floats(min_value=1.0, max_value=500.0, allow_nan=False, allow_infinity=False),
        ),
        min_size=1,
        max_size=25,
    )
)
@settings(max_examples=80, deadline=None)
def test_pareto_frontier_property(
    tuples: list[tuple[float, float, float]],
) -> None:
    points = [
        ParetoPoint(label=f"p{i}", quality=q, peak_ram_mb=r, tpot_ms=t)
        for i, (q, r, t) in enumerate(tuples)
    ]
    classified = classify_pareto(points, envelope_gb=24)
    fitting = [c for c in classified if c.fits_envelope]
    frontier = [c for c in fitting if c.is_frontier]
    dominated = [c for c in fitting if not c.is_frontier]

    # 1. No frontier point is dominated by any other fitting point.
    for fp in frontier:
        for other in fitting:
            if fp.point is other.point:
                continue
            assert not dominates(other.point, fp.point)

    # 2. Every non-frontier fitting point is dominated by at least one frontier point.
    for dp in dominated:
        assert dp.dominated_by is not None
        assert any(dominates(fp.point, dp.point) for fp in frontier)
