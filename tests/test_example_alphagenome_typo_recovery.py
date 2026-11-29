"""Offline tests for the minimal public ARES dynamic PDA typo recovery example."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ares import TaskSpec
from examples.alphagenome_typo_recovery import (
    PMC13213313_PAPER,
    VARIANT_DATA,
    build_machine,
)


def test_minimal_typo_recovery_spawns_dynamic_branch(tmp_path: Path) -> None:
    scored: list[str] = []

    def _scorer(rsid: str) -> dict[str, Any]:
        scored.append(rsid)
        return dict(VARIANT_DATA[rsid])

    result = build_machine(scorer=_scorer).run(
        TaskSpec(state="extract", input=PMC13213313_PAPER),
        run_dir=tmp_path / "typo_run",
    )

    assert result.status == "done"
    assert isinstance(result.output, dict)
    assert result.output["verdict"] == "abstract_typo_recovered"
    assert result.output["initial_rsid"] == "rs12740347"
    assert result.output["recovered_rsid"] == "rs12740374"
    assert result.output["recovered_distance_bp"] == 0
    assert scored == ["rs12740347", "rs12740374"]


def test_minimal_normal_paper_skips_recovery_branch(tmp_path: Path) -> None:
    scored: list[str] = []

    def _scorer(rsid: str) -> dict[str, Any]:
        scored.append(rsid)
        return dict(VARIANT_DATA[rsid])

    clean_paper = {
        **PMC13213313_PAPER,
        "abstract": "Fine-mapping identified rs12740374 at the SORT1 locus in human liver.",
    }
    result = build_machine(scorer=_scorer).run(
        TaskSpec(state="extract", input=clean_paper),
        run_dir=tmp_path / "clean_run",
    )

    assert result.status == "done"
    assert isinstance(result.output, dict)
    assert result.output["verdict"] == "verified"
    assert result.output["rsid"] == "rs12740374"
    assert result.output["distance_bp"] == 0
    assert scored == ["rs12740374"]
