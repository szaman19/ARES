"""Offline tests for the ``examples.dynamic_solver`` quickstart."""

from __future__ import annotations

import json
import re
from pathlib import Path

from ares.ext.solver import SolveResult
from examples.dynamic_solver.run import main as dynamic_main


def test_dynamic_solver_quickstart_mock_bundle_and_viz(
    tmp_path: Path,
    capsys: object,
) -> None:
    run_dir = tmp_path / "dyn_run"
    viz_out = tmp_path / "dyn_trace.html"

    rc = dynamic_main(
        [
            "--mock",
            "--run-dir",
            str(run_dir),
            "--viz-out",
            str(viz_out),
            "--json",
        ]
    )
    assert rc == 0

    captured = capsys.readouterr()  # type: ignore[attr-defined]
    parsed = SolveResult.model_validate_json(captured.out)
    assert parsed.status == "verified"
    assert parsed.solution == 491
    assert parsed.stats.verifications_run == 1
    assert set(parsed.usage_by_role.keys()) == {"planner", "worker"}

    for fname in ("result.json", "graph.json", "solver_events.jsonl", "state.json", "events.jsonl"):
        assert (run_dir / fname).exists(), f"Missing {fname}"

    graph = json.loads((run_dir / "graph.json").read_text(encoding="utf-8"))
    assert graph["schema_version"] == "1.0"
    assert viz_out.exists()
    html_text = viz_out.read_text(encoding="utf-8")
    assert "ARES Dynamic Solver Quickstart" in html_text
    assert not re.search(r"<(script|link)[^>]+https?://", html_text, re.IGNORECASE)
