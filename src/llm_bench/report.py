"""SVG plot generation, ``results/RESULTS.md`` builder, and README table updater."""

from __future__ import annotations

import html
import re
from collections.abc import Sequence
from pathlib import Path

from llm_bench.contract import InferenceRecord, read_jsonl
from llm_bench.pareto import (
    DEFAULT_RAM_ENVELOPES_GB,
    ParetoPoint,
    classify_pareto,
    pareto_by_envelopes,
    points_from_records,
)


def _escape(text: str) -> str:
    return html.escape(text, quote=True)


def render_pareto_svg(
    points: Sequence[ParetoPoint],
    out_path: Path,
    *,
    envelope_gb: int = 8,
    title: str = "LLM Inference Pareto Frontier (8 GB RAM Envelope, Simulated)",
) -> Path:
    """Write a crisp standalone SVG plotting quality vs TPOT with Pareto classification."""
    width = 760
    height = 440
    margin_l = 74
    margin_r = 36
    margin_t = 58
    margin_b = 64
    plot_w = width - margin_l - margin_r
    plot_h = height - margin_t - margin_b

    classified = classify_pareto(points, envelope_gb=envelope_gb)
    if not classified:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">'
            '<text x="40" y="60" font-family="sans-serif" font-size="14">No Pareto data</text>'
            "</svg>\n",
            encoding="utf-8",
        )
        return out_path

    xs = [c.point.tpot_ms for c in classified]
    ys = [c.point.quality for c in classified]
    x_min = max(0.0, min(xs) * 0.85)
    x_max = max(xs) * 1.12
    y_min = max(0.0, min(ys) - 0.05)
    y_max = min(1.0, max(ys) + 0.05)
    if x_max <= x_min:
        x_max = x_min + 1.0
    if y_max <= y_min:
        y_max = y_min + 0.1

    def sx(val: float) -> float:
        return margin_l + ((val - x_min) / (x_max - x_min)) * plot_w

    def sy(val: float) -> float:
        return margin_t + plot_h - ((val - y_min) / (y_max - y_min)) * plot_h

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fafaf9"/>',
        f'<rect x="{margin_l}" y="{margin_t}" width="{plot_w}" height="{plot_h}" '
        'fill="#ffffff" stroke="#d6d3d1" stroke-width="1"/>',
        f'<text x="{margin_l}" y="28" font-family="ui-sans-serif, system-ui, sans-serif" '
        f'font-size="15" font-weight="600" fill="#1c1917">{_escape(title)}</text>',
        f'<text x="{margin_l}" y="45" font-family="ui-sans-serif, system-ui, sans-serif" '
        'font-size="11" fill="#57534e">'
        "Left and up is better (lower TPOT ms, higher quality). "
        "RAM and TPOT use Apple M3 roofline; quality is illustrative.</text>",
    ]

    # Grid lines and ticks
    for step in range(5):
        frac = step / 4.0
        xv = x_min + frac * (x_max - x_min)
        xp = sx(xv)
        parts.append(
            f'<line x1="{xp:.1f}" y1="{margin_t}" x2="{xp:.1f}" y2="{margin_t + plot_h}" '
            'stroke="#e7e5e4" stroke-dasharray="3,3"/>'
        )
        parts.append(
            f'<text x="{xp:.1f}" y="{margin_t + plot_h + 18}" text-anchor="middle" '
            'font-family="ui-monospace, monospace" font-size="10" fill="#57534e">'
            f"{xv:.0f}</text>"
        )
        yv = y_min + frac * (y_max - y_min)
        yp = sy(yv)
        parts.append(
            f'<line x1="{margin_l}" y1="{yp:.1f}" x2="{margin_l + plot_w}" y2="{yp:.1f}" '
            'stroke="#e7e5e4" stroke-dasharray="3,3"/>'
        )
        parts.append(
            f'<text x="{margin_l - 8}" y="{yp + 3.5:.1f}" text-anchor="end" '
            'font-family="ui-monospace, monospace" font-size="10" fill="#57534e">'
            f"{yv:.2f}</text>"
        )

    # Axis labels
    parts.append(
        f'<text x="{margin_l + plot_w / 2:.1f}" y="{height - 16}" text-anchor="middle" '
        'font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" fill="#292524">'
        "Estimated TPOT (ms / token, lower is better)</text>"
    )
    parts.append(
        f'<text transform="translate(20,{margin_t + plot_h / 2:.1f}) rotate(-90)" '
        'text-anchor="middle" font-family="ui-sans-serif, system-ui, sans-serif" '
        'font-size="12" fill="#292524">Quality Score (higher is better)</text>'
    )

    # Connect frontier points sorted by TPOT ascending
    frontier = sorted(
        [c for c in classified if c.fits_envelope and c.is_frontier],
        key=lambda c: c.point.tpot_ms,
    )
    if len(frontier) >= 2:
        pts_attr = " ".join(
            f"{sx(c.point.tpot_ms):.1f},{sy(c.point.quality):.1f}" for c in frontier
        )
        parts.append(
            f'<polyline fill="none" stroke="#0f766e" stroke-width="2" points="{pts_attr}"/>'
        )

    # Draw points
    label_offsets = [
        (8, -7),
        (8, 12),
        (-8, -7),
    ]
    for idx, c in enumerate(classified):
        xp = sx(c.point.tpot_ms)
        yp = sy(c.point.quality)
        if not c.fits_envelope:
            fill = "#d6d3d1"
            stroke = "#a8a29e"
            radius = 4.5
        elif c.is_frontier:
            fill = "#0f766e"
            stroke = "#115e59"
            radius = 6.0
        else:
            fill = "#d97706"
            stroke = "#92400e"
            radius = 4.5
        parts.append(
            f'<circle cx="{xp:.1f}" cy="{yp:.1f}" r="{radius:.1f}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.2"/>'
        )
        if c.is_frontier or not c.fits_envelope:
            dx, dy = label_offsets[idx % len(label_offsets)]
            anchor = "start" if dx > 0 else "end"
            if xp > width - 170:
                dx = -8
                anchor = "end"
            label_color = "#115e59" if c.is_frontier else "#78716c"
            parts.append(
                f'<text x="{xp + dx:.1f}" y="{yp + dy:.1f}" text-anchor="{anchor}" '
                'font-family="ui-monospace, monospace" font-size="9.5" '
                f'fill="{label_color}">{_escape(c.point.label)}</text>'
            )

    # Legend
    lx = margin_l + plot_w - 235
    ly = margin_t + plot_h - 56
    parts.extend(
        [
            f'<rect x="{lx}" y="{ly}" width="225" height="48" rx="4" '
            'fill="#fafaf9" stroke="#d6d3d1"/>',
            f'<circle cx="{lx + 14}" cy="{ly + 14}" r="4.5" fill="#0f766e" stroke="#115e59"/>',
            f'<text x="{lx + 26}" y="{ly + 18}" font-family="sans-serif" font-size="10.5" '
            f'fill="#1c1917">Pareto optimal (fits {envelope_gb} GB)</text>',
            f'<circle cx="{lx + 14}" cy="{ly + 29}" r="4" fill="#d97706" stroke="#92400e"/>',
            f'<text x="{lx + 26}" y="{ly + 33}" font-family="sans-serif" font-size="10.5" '
            'fill="#1c1917">Dominated within envelope</text>',
            f'<circle cx="{lx + 14}" cy="{ly + 42}" r="4" fill="#d6d3d1" stroke="#a8a29e"/>',
            f'<text x="{lx + 26}" y="{ly + 45}" font-family="sans-serif" font-size="10.5" '
            f'fill="#57534e">Exceeds {envelope_gb} GB RAM</text>',
        ]
    )

    parts.append("</svg>\n")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path


def render_goodput_svg(
    records: Sequence[InferenceRecord],
    out_path: Path,
    *,
    title: str = "Open-Loop Poisson Load: Throughput vs SLA Goodput (Simulated ASGI)",
) -> Path:
    """Write a standalone SVG comparing raw throughput, SLA goodput, and TTFT p95."""
    width = 760
    height = 440
    margin_l = 68
    margin_r = 72
    margin_t = 58
    margin_b = 64
    plot_w = width - margin_l - margin_r
    plot_h = height - margin_t - margin_b

    rows = [
        r
        for r in records
        if r.config.method == "open-loop"
        and r.latency is not None
        and r.latency.goodput_rps is not None
        and "arrival_rate_rps" in r.config.extra
    ]
    rows.sort(key=lambda r: float(r.config.extra["arrival_rate_rps"]))

    if not rows:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">'
            '<text x="40" y="60" font-family="sans-serif" font-size="14">'
            "No open-loop goodput data</text></svg>\n",
            encoding="utf-8",
        )
        return out_path

    rates = [float(r.config.extra["arrival_rate_rps"]) for r in rows]
    throughputs = [float(r.config.extra.get("throughput_rps", 0.0)) for r in rows]
    goodputs = [float(r.latency.goodput_rps or 0.0) for r in rows if r.latency is not None]
    ttft95s = [float(r.latency.ttft_ms_p95 or 0.0) for r in rows if r.latency is not None]

    x_min = 0.0
    x_max = max(rates) * 1.08
    y1_max = max(max(throughputs, default=1.0), max(goodputs, default=1.0), 1.0) * 1.2
    y2_max = max(max(ttft95s, default=1.0), 1.0) * 1.2

    def sx(val: float) -> float:
        return margin_l + ((val - x_min) / (x_max - x_min)) * plot_w

    def sy1(val: float) -> float:
        return margin_t + plot_h - (val / y1_max) * plot_h

    def sy2(val: float) -> float:
        return margin_t + plot_h - (val / y2_max) * plot_h

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fafaf9"/>',
        f'<rect x="{margin_l}" y="{margin_t}" width="{plot_w}" height="{plot_h}" '
        'fill="#ffffff" stroke="#d6d3d1" stroke-width="1"/>',
        f'<text x="{margin_l}" y="28" font-family="ui-sans-serif, system-ui, sans-serif" '
        f'font-size="15" font-weight="600" fill="#1c1917">{_escape(title)}</text>',
        f'<text x="{margin_l}" y="45" font-family="ui-sans-serif, system-ui, sans-serif" '
        'font-size="11" fill="#57534e">'
        "Left axis: req/s (higher is better). Right axis: TTFT p95 ms (lower is better).</text>",
    ]

    for step in range(5):
        frac = step / 4.0
        xv = x_min + frac * (x_max - x_min)
        xp = sx(xv)
        parts.append(
            f'<line x1="{xp:.1f}" y1="{margin_t}" x2="{xp:.1f}" y2="{margin_t + plot_h}" '
            'stroke="#e7e5e4" stroke-dasharray="3,3"/>'
        )
        parts.append(
            f'<text x="{xp:.1f}" y="{margin_t + plot_h + 18}" text-anchor="middle" '
            'font-family="ui-monospace, monospace" font-size="10" fill="#57534e">'
            f"{xv:.1f}</text>"
        )
        y1v = frac * y1_max
        yp = sy1(y1v)
        parts.append(
            f'<line x1="{margin_l}" y1="{yp:.1f}" x2="{margin_l + plot_w}" y2="{yp:.1f}" '
            'stroke="#e7e5e4" stroke-dasharray="3,3"/>'
        )
        parts.append(
            f'<text x="{margin_l - 8}" y="{yp + 3.5:.1f}" text-anchor="end" '
            'font-family="ui-monospace, monospace" font-size="10" fill="#0f766e">'
            f"{y1v:.1f}</text>"
        )
        y2v = frac * y2_max
        parts.append(
            f'<text x="{margin_l + plot_w + 8}" y="{yp + 3.5:.1f}" text-anchor="start" '
            'font-family="ui-monospace, monospace" font-size="10" fill="#b45309">'
            f"{y2v:.0f}</text>"
        )

    parts.append(
        f'<text x="{margin_l + plot_w / 2:.1f}" y="{height - 16}" text-anchor="middle" '
        'font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" fill="#292524">'
        "Offered Poisson Arrival Rate (req/s)</text>"
    )
    parts.append(
        f'<text transform="translate(20,{margin_t + plot_h / 2:.1f}) rotate(-90)" '
        'text-anchor="middle" font-family="ui-sans-serif, system-ui, sans-serif" '
        'font-size="12" fill="#0f766e">Throughput / Goodput (req/s)</text>'
    )
    parts.append(
        f'<text transform="translate({width - 18},{margin_t + plot_h / 2:.1f}) rotate(90)" '
        'text-anchor="middle" font-family="ui-sans-serif, system-ui, sans-serif" '
        'font-size="12" fill="#b45309">TTFT p95 (ms)</text>'
    )

    tp_pts = " ".join(f"{sx(x):.1f},{sy1(y):.1f}" for x, y in zip(rates, throughputs, strict=True))
    gp_pts = " ".join(f"{sx(x):.1f},{sy1(y):.1f}" for x, y in zip(rates, goodputs, strict=True))
    tt_pts = " ".join(f"{sx(x):.1f},{sy2(y):.1f}" for x, y in zip(rates, ttft95s, strict=True))

    parts.append(
        f'<polyline fill="none" stroke="#334155" stroke-width="2" stroke-dasharray="5,4" '
        f'points="{tp_pts}"/>'
    )
    parts.append(f'<polyline fill="none" stroke="#0f766e" stroke-width="2.5" points="{gp_pts}"/>')
    parts.append(f'<polyline fill="none" stroke="#b45309" stroke-width="2" points="{tt_pts}"/>')

    for x, tp, gp, tt in zip(rates, throughputs, goodputs, ttft95s, strict=True):
        xp = sx(x)
        parts.append(f'<circle cx="{xp:.1f}" cy="{sy1(tp):.1f}" r="3.5" fill="#334155"/>')
        parts.append(f'<circle cx="{xp:.1f}" cy="{sy1(gp):.1f}" r="4.5" fill="#0f766e"/>')
        parts.append(f'<circle cx="{xp:.1f}" cy="{sy2(tt):.1f}" r="3.5" fill="#b45309"/>')

    lx = margin_l + 14
    ly = margin_t + 12
    parts.extend(
        [
            f'<rect x="{lx}" y="{ly}" width="210" height="54" rx="4" '
            'fill="#fafaf9" stroke="#d6d3d1"/>',
            f'<line x1="{lx + 10}" y1="{ly + 14}" x2="{lx + 28}" y2="{ly + 14}" '
            'stroke="#334155" stroke-width="2" stroke-dasharray="5,3"/>',
            f'<text x="{lx + 35}" y="{ly + 18}" font-family="sans-serif" font-size="10.5" '
            'fill="#1c1917">Raw throughput (req/s)</text>',
            f'<line x1="{lx + 10}" y1="{ly + 29}" x2="{lx + 28}" y2="{ly + 29}" '
            'stroke="#0f766e" stroke-width="2.5"/>',
            f'<text x="{lx + 35}" y="{ly + 33}" font-family="sans-serif" font-size="10.5" '
            'fill="#1c1917">SLA goodput (req/s)</text>',
            f'<line x1="{lx + 10}" y1="{ly + 44}" x2="{lx + 28}" y2="{ly + 44}" '
            'stroke="#b45309" stroke-width="2"/>',
            f'<text x="{lx + 35}" y="{ly + 48}" font-family="sans-serif" font-size="10.5" '
            'fill="#1c1917">TTFT p95 (ms, right axis)</text>',
        ]
    )

    parts.append("</svg>\n")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path


def _fmt(val: float | None, digits: int = 2) -> str:
    if val is None:
        return "-"
    return f"{val:.{digits}f}"


def format_roofline_table(records: Sequence[InferenceRecord]) -> str:
    """Format roofline records as a Markdown table."""
    if not records:
        return "_No roofline results recorded yet. Run `make results` to generate._"
    lines = [
        "| Hardware | Model | Bits (W/KV) | Ctx | Weights (MiB) | KV B/tok | "
        "Min TPOT (ms) | Peak tok/s | AI (F/B) | Regime |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in records:
        ex = r.config.extra
        ai_val = float(ex["arithmetic_intensity"]) if "arithmetic_intensity" in ex else None
        lines.append(
            f"| {r.hardware.chip_or_gpu} | {r.model.name} | "
            f"W{r.model.weight_bits:g}/KV{r.model.kv_bits:g} | {r.config.context_len} | "
            f"{_fmt(r.memory.weights_mb if r.memory else None, 1)} | "
            f"{_fmt(r.memory.kv_bytes_per_token if r.memory else None, 0)} | "
            f"{_fmt(r.latency.tpot_ms_p50 if r.latency else None, 2)} | "
            f"{_fmt(r.latency.decode_tok_s if r.latency else None, 1)} | "
            f"{_fmt(ai_val, 2)} | "
            f"{ex.get('regime', '-')} |"
        )
    return "\n".join(lines)


def format_loadtest_table(records: Sequence[InferenceRecord]) -> str:
    """Format closed-loop and open-loop load-test records as a Markdown table."""
    if not records:
        return "_No load-test results recorded yet. Run `make results` to generate._"
    lines = [
        "| Mode | Load | N | Throughput (rps) | SLA Goodput (rps) | SLA Pass % | "
        "TTFT p50/p95 (ms) | TPOT p50/p95 (ms) | Queue p95 (ms) | Errors |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |",
    ]
    for r in records:
        ex = r.config.extra
        if r.config.method == "open-loop":
            load_str = f"{_fmt(float(ex.get('arrival_rate_rps', 0.0)), 1)} rps"
        else:
            load_str = f"c={ex.get('concurrency', r.config.batch_size)}"
        lat = r.latency
        ttft_50 = _fmt(lat.ttft_ms_p50 if lat else None, 1)
        ttft_95 = _fmt(lat.ttft_ms_p95 if lat else None, 1)
        tpot_50 = _fmt(lat.tpot_ms_p50 if lat else None, 1)
        tpot_95 = _fmt(lat.tpot_ms_p95 if lat else None, 1)
        ttft = f"{ttft_50} / {ttft_95}"
        tpot = f"{tpot_50} / {tpot_95}"
        q95 = float(ex["queue_wait_ms_p95"]) if ex.get("queue_wait_ms_p95") is not None else None
        lines.append(
            f"| {r.config.method} | {load_str} | {ex.get('num_requests', '-')} | "
            f"{_fmt(float(ex['throughput_rps']) if 'throughput_rps' in ex else None, 2)} | "
            f"{_fmt(lat.goodput_rps if lat else None, 2)} | "
            f"{_fmt(float(ex['sla_pass_rate_pct']) if 'sla_pass_rate_pct' in ex else None, 1)}% | "
            f"{ttft} | {tpot} | {_fmt(q95, 1)} | {ex.get('failed', 0)} |"
        )
    return "\n".join(lines)


def format_pareto_table(points: Sequence[ParetoPoint], envelope_gb: int = 8) -> str:
    """Format Pareto classification for a RAM envelope as a Markdown table."""
    if not points:
        return "_No Pareto data recorded yet. Run `make results` to generate._"
    classified = classify_pareto(points, envelope_gb=envelope_gb)
    lines = [
        "| Config | Quality (sim) | Peak RAM (MiB) | TPOT (ms) | Status | Dominated by |",
        "| --- | ---: | ---: | ---: | --- | --- |",
    ]
    for c in classified:
        if not c.fits_envelope:
            status = f"exceeds {envelope_gb} GB"
            dom = "-"
        elif c.is_frontier:
            status = "frontier"
            dom = "-"
        else:
            status = "dominated"
            dom = c.dominated_by or "-"
        lines.append(
            f"| {c.point.label} | {c.point.quality:.2f} | {c.point.peak_ram_mb:.1f} | "
            f"{c.point.tpot_ms:.2f} | {status} | {dom} |"
        )
    return "\n".join(lines)


def _replace_marker_block(text: str, marker: str, body: str) -> str:
    pattern = re.compile(
        rf"(<!--\s*results:{re.escape(marker)}:start\s*-->)(.*?)(<!--\s*results:{re.escape(marker)}:end\s*-->)",
        re.DOTALL,
    )
    replacement = rf"\1\n{body}\n\3"
    return pattern.sub(replacement, text)


def _load_if_exists(path: Path) -> list[InferenceRecord]:
    if not path.exists():
        return []
    return read_jsonl(path)


def build_reports(
    results_dir: Path = Path("results"),
    docs_dir: Path = Path("docs"),
    readme_path: Path = Path("README.md"),
) -> dict[str, Path]:
    """Read raw JSONL files under ``results_dir`` and regenerate reports, SVGs, and README."""
    roofline_records = _load_if_exists(results_dir / "roofline.jsonl")
    loadtest_records = _load_if_exists(results_dir / "loadtest_simulated.jsonl")
    pareto_records = _load_if_exists(results_dir / "pareto_synthetic.jsonl")

    pareto_points = points_from_records(pareto_records)

    pareto_svg = render_pareto_svg(
        pareto_points,
        docs_dir / "pareto_frontier.svg",
        envelope_gb=8,
    )
    goodput_svg = render_goodput_svg(
        loadtest_records,
        docs_dir / "goodput_curve.svg",
    )

    roofline_md = format_roofline_table(roofline_records)
    loadtest_md = format_loadtest_table(loadtest_records)
    pareto_md = format_pareto_table(pareto_points, envelope_gb=8)

    # Envelope summary across 4/8/12/24 GB
    env_lines = [
        "| Envelope (GB) | Fitting Configs | Frontier Configs | Best Quality on Frontier |",
        "| ---: | ---: | ---: | --- |",
    ]
    if pareto_points:
        by_env = pareto_by_envelopes(pareto_points, DEFAULT_RAM_ENVELOPES_GB)
        for env_gb, items in by_env.items():
            fitting = [c for c in items if c.fits_envelope]
            frontier = [c for c in fitting if c.is_frontier]
            best = max(frontier, key=lambda c: c.point.quality).point.label if frontier else "-"
            env_lines.append(f"| {env_gb} | {len(fitting)} | {len(frontier)} | {best} |")
    else:
        env_lines.append("| - | 0 | 0 | - |")
    env_md = "\n".join(env_lines)

    # Check if any Colab GPU results exist.
    colab_dir = results_dir / "colab"
    colab_files = sorted(colab_dir.glob("*.jsonl")) if colab_dir.exists() else []
    colab_records: list[InferenceRecord] = []
    for cf in colab_files:
        colab_records.extend(read_jsonl(cf))
    if colab_records:
        colab_lines = [
            "Real GPU runs from `results/colab/*.jsonl` (`is_simulated=false`). "
            "`Qwen/Qwen2.5-7B-Instruct` sweeps require >= 20 GB VRAM (L4/A100).",
            "",
            "| Run | GPU | Model | TTFT p50/p95 (ms) | TPOT p50 (ms) | Decode (tok/s) "
            "| Goodput (rps) | BW Util (%) |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for rec in colab_records:
            lat = rec.latency
            mem = rec.memory
            ttft = (
                f"{lat.ttft_ms_p50:.1f} / {lat.ttft_ms_p95:.1f}"
                if lat and lat.ttft_ms_p50 is not None and lat.ttft_ms_p95 is not None
                else "-"
            )
            tpot = f"{lat.tpot_ms_p50:.2f}" if lat and lat.tpot_ms_p50 is not None else "-"
            dec = f"{lat.decode_tok_s:.1f}" if lat and lat.decode_tok_s is not None else "-"
            gp = f"{lat.goodput_rps:.2f}" if lat and lat.goodput_rps is not None else "-"
            bw = (
                f"{mem.bw_utilization_pct:.1f}%"
                if mem and mem.bw_utilization_pct is not None
                else "-"
            )
            colab_lines.append(
                f"| `{rec.run_id}` | `{rec.hardware.chip_or_gpu}` | `{rec.model.name}` "
                f"| {ttft} | {tpot} | {dec} | {gp} | {bw} |"
            )
        colab_section = "\n".join(colab_lines)
        colab_heading = "## 4. Measured on Colab Pro GPU (Real Open-Weight Models)"
        colab_readme_block = (
            "## Measured on Colab Pro GPU (Real Open-Weight Models)\n\n"
            + colab_section
            + "\n\nNotebook: [`notebooks/colab_inference_benchmark.ipynb`]"
            "(notebooks/colab_inference_benchmark.ipynb)."
        )
    else:
        colab_heading = "## 4. Not yet run (Colab Pro GPU / real engine sweeps)"
        colab_section = (
            "No Colab Pro GPU JSONL files found yet. "
            "Run `scripts/run_colab.py` on an L4 or A100 runtime."
        )
        colab_readme_block = (
            "## Not yet run (Colab Pro GPU / real engine sweeps)\n\n"
            + colab_section
            + "\n\nOpen [`notebooks/colab_inference_benchmark.ipynb`]"
            "(notebooks/colab_inference_benchmark.ipynb) on a Colab Pro L4 or A100 runtime."
        )

    results_md = "\n".join(
        [
            "# Benchmark Results",
            "",
            "All tables below are generated directly from raw `inference-contract/v1` JSONL files "
            "under `results/` by `llm-bench report`.",
            "",
            "Note on provenance: the roofline table uses analytical hardware specs; the load-test "
            "table runs against the in-process simulated FastAPI ASGI server "
            "(`is_simulated=true`); "
            "the Pareto quality column uses illustrative synthetic scores until real eval records "
            "are imported.",
            "",
            "## 1. Physics Roofline Estimates",
            "",
            "Source: `results/roofline.jsonl`",
            "",
            roofline_md,
            "",
            "## 2. Simulated ASGI Load Tests (Closed-Loop vs Open-Loop Poisson)",
            "",
            "Source: `results/loadtest_simulated.jsonl` (in-process `fake_server`, Apple M3 "
            "100 GB/s model, 72% efficiency, `max_concurrency=2`).",
            "",
            loadtest_md,
            "",
            "![Open-loop goodput curve](../docs/goodput_curve.svg)",
            "",
            "## 3. Fixed-RAM Pareto Analysis (8 GB Envelope, Synthetic Quality)",
            "",
            "Source: `results/pareto_synthetic.jsonl`",
            "",
            env_md,
            "",
            pareto_md,
            "",
            "![Pareto frontier](../docs/pareto_frontier.svg)",
            "",
            colab_heading,
            "",
            colab_section,
            "",
        ]
    )

    results_md_path = results_dir / "RESULTS.md"
    results_md_path.parent.mkdir(parents=True, exist_ok=True)
    results_md_path.write_text(results_md, encoding="utf-8")

    outputs: dict[str, Path] = {
        "results_md": results_md_path,
        "pareto_svg": pareto_svg,
        "goodput_svg": goodput_svg,
    }

    if readme_path.exists():
        content = readme_path.read_text(encoding="utf-8")
        content = _replace_marker_block(content, "roofline", roofline_md)
        content = _replace_marker_block(content, "loadtest", loadtest_md)
        content = _replace_marker_block(content, "pareto", pareto_md)
        content = _replace_marker_block(content, "colab", colab_readme_block)
        readme_path.write_text(content, encoding="utf-8")
        outputs["readme"] = readme_path

    return outputs
