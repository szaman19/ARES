"""JSON Schema export utilities for the frozen L2 schema_version="1.0" contract."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from ares.ext.solver.models import (
    InputRequest,
    LogicalGraphSnapshot,
    ProblemSpec,
    SolverEvent,
    SolveResult,
    ValidationReport,
)

CONTRACT_MODELS: dict[str, type[BaseModel]] = {
    "ProblemSpec": ProblemSpec,
    "ValidationReport": ValidationReport,
    "InputRequest": InputRequest,
    "SolveResult": SolveResult,
    "SolverEvent": SolverEvent,
    "LogicalGraphSnapshot": LogicalGraphSnapshot,
}


def get_contract_schemas() -> dict[str, dict[str, Any]]:
    """Return ``model_json_schema()`` dictionaries for all frozen L2 contract models."""
    return {name: model.model_json_schema() for name, model in CONTRACT_MODELS.items()}


def export_contract_schemas(out_dir: str | Path) -> dict[str, Path]:
    """Write ``<ModelName>.schema.json`` files for all frozen L2 contract models."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for name, schema in get_contract_schemas().items():
        path = target_dir / f"{name}.schema.json"
        encoded = json.dumps(schema, indent=2, sort_keys=True) + "\n"
        path.write_text(encoded, encoding="utf-8")
        written[name] = path
    return written
