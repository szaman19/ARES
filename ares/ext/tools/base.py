"""Minimal tool protocol and execution context for ARES L2 extensions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from ares.store import ArtifactStore
from ares.types import ArtifactRef


class ToolResult(BaseModel):
    """Structured result returned by an ARES L2 Tool."""

    ok: bool
    output: Any = None
    error: str | None = None
    artifacts: list[ArtifactRef] = Field(default_factory=list)


@dataclass
class ToolContext:
    """Execution context supplied to a Tool invocation."""

    store: ArtifactStore
    task_id: str
    run_dir: Path | None = None


@runtime_checkable
class Tool(Protocol):
    """Protocol for domain-agnostic tools registered on an ARES Solver."""

    name: str
    description: str
    parameters_schema: dict[str, Any]

    def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        """Execute the tool with validated arguments and return a ToolResult."""
        ...
