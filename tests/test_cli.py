"""Smoke tests for ``llm-bench`` CLI subcommands."""

from __future__ import annotations

import json
from pathlib import Path

from llm_bench.cli import main


def test_cli_demo_smoke(capsys: object) -> None:
    rc = main(["demo", "--requests", "4", "--time-scale", "0.05"])
    assert rc == 0


def test_cli_roofline_and_pareto_json(capsys: object) -> None:
    rc_roof = main(
        [
            "roofline",
            "--hardware",
            "apple-m3",
            "--model",
            "qwen2.5-7b",
            "--weight-bits",
            "4",
            "--kv-bits",
            "16",
            "--json",
        ]
    )
    assert rc_roof == 0
    out_roof = capsys.readouterr().out  # type: ignore[attr-defined]
    parsed_roof = json.loads(out_roof)
    assert parsed_roof["regime"] == "memory-bound"

    rc_par = main(["pareto", "--envelope-gb", "8", "--json"])
    assert rc_par == 0
    out_par = capsys.readouterr().out  # type: ignore[attr-defined]
    parsed_par = json.loads(out_par)
    assert len(parsed_par) > 0
    assert any(row["is_frontier"] for row in parsed_par)


def test_cli_probe_and_report_pipeline(tmp_path: Path) -> None:
    assert main(["probe-agent-serve", "--fake"]) == 0

    results_dir = tmp_path / "results"
    docs_dir = tmp_path / "docs"
    readme = tmp_path / "README.md"
    readme.write_text(
        "# Test\n"
        "<!-- results:roofline:start -->\nold\n<!-- results:roofline:end -->\n"
        "<!-- results:loadtest:start -->\nold\n<!-- results:loadtest:end -->\n"
        "<!-- results:pareto:start -->\nold\n<!-- results:pareto:end -->\n",
        encoding="utf-8",
    )

    rc = main(
        [
            "report",
            "--results-dir",
            str(results_dir),
            "--docs-dir",
            str(docs_dir),
            "--readme",
            str(readme),
        ]
    )
    assert rc == 0
    assert (results_dir / "RESULTS.md").exists()
    assert (docs_dir / "pareto_frontier.svg").exists()
    assert (docs_dir / "goodput_curve.svg").exists()
    assert "No roofline results recorded yet" in readme.read_text(encoding="utf-8")
