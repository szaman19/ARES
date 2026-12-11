"""Frozen schema_version="1.0" Pydantic data contracts for ARES L2 Solver."""

from __future__ import annotations

import threading
from typing import Any, Literal

from pydantic import BaseModel, Field

from ares.types import ArtifactRef, RunBudget, TaskStatus, Usage

SchemaVersion = Literal["1.0"]

SolveStatus = Literal["verified", "unverified", "suspended", "failed", "budget_exceeded"]

SolverEventType = Literal[
    "plan_created",
    "task_added",
    "task_started",
    "task_updated",
    "task_completed",
    "task_failed",
    "dep_added",
    "dep_removed",
    "branch_pruned",
    "note_published",
    "candidate_verified",
    "replan_triggered",
    "input_requested",
    "input_received",
    "finished",
]

LogicalTaskKind = Literal["plan", "work", "verify", "user_input", "replan", "combine"]


class DataSource(BaseModel):
    """Domain-agnostic pointer to an input file, directory, URI, or ArtifactRef."""

    name: str
    kind: str = "file"
    uri: str
    description: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class ProblemSpec(BaseModel):
    """Frozen L2 inbound problem specification."""

    schema_version: SchemaVersion = "1.0"
    goal: str
    constraints: list[str] = Field(default_factory=list)
    data_sources: list[DataSource] = Field(default_factory=list)
    context_artifacts: list[ArtifactRef] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class VerificationResult(BaseModel):
    """Deterministic outcome returned by a Verifier."""

    passed: bool
    score: float | None = None
    diagnostics: str | dict[str, Any] = ""
    artifacts: list[ArtifactRef] = Field(default_factory=list)


class ValidationIssue(BaseModel):
    """Structured pre-flight validation error or warning."""

    code: str
    path: str
    message: str
    severity: Literal["error", "warning"] = "error"


class ValidationReport(BaseModel):
    """Aggregate report returned by ``validate(spec, verifier, tools)``."""

    schema_version: SchemaVersion = "1.0"
    ok: bool
    issues: list[ValidationIssue] = Field(default_factory=list)


class SpecValidationError(ValueError):
    """Raised when pre-flight validation fails before Solver execution."""

    def __init__(self, report: ValidationReport) -> None:
        self.report = report
        summary = "; ".join(f"[{i.code}] {i.path}: {i.message}" for i in report.issues)
        super().__init__(f"ProblemSpec validation failed: {summary or 'unknown error'}")


class InputRequest(BaseModel):
    """First-class user-I/O / clarification request emitted by a solving task."""

    request_id: str
    task_id: str
    prompt: str
    kind: Literal["text", "choice", "file", "json"] = "text"
    choices: list[str] | None = None
    input_schema: dict[str, Any] | None = None
    default: Any = None
    required: bool = True


class SolverConfig(BaseModel):
    """Configuration controlling Solver execution, concurrency, and replanning."""

    budget: RunBudget = Field(default_factory=RunBudget)
    max_concurrent: int = 4
    max_replans: int | None = 10
    replan_interval_tasks: int | None = None
    validate_before_run: bool = True
    max_prompt_chars: int | None = None
    planner_max_prompt_chars: int | None = None
    worker_max_prompt_chars: int | None = None
    worker_max_tool_steps: int = 8
    replan_max_tool_steps: int = 5
    event_driven_replan: bool = True
    best_runs_k: int = 4
    failing_runs_k: int = 5
    proc_interface: Literal["guided", "fs", "off"] = "guided"
    proc_ask_max_queries: int = 4
    enable_tool_cache: bool = True
    irq_on_verify_failure: bool = True
    allow_tool_synthesis: bool = False
    max_synthesized_tools: int = 8
    synthesized_tool_timeout_s: float = 10.0


class CancelToken:
    """Thread-safe cooperative cancellation handle passed to Solver runs."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._reason: str | None = None

    def cancel(self, reason: str = "cancelled_by_caller") -> None:
        """Request cancellation with a descriptive reason."""
        with self._lock:
            if not self._event.is_set():
                self._reason = reason
                self._event.set()

    @property
    def is_cancelled(self) -> bool:
        """Return True once ``cancel()`` has been called."""
        return self._event.is_set()

    @property
    def reason(self) -> str | None:
        """Return the cancellation reason if cancelled, else None."""
        with self._lock:
            return self._reason


class SolveStats(BaseModel):
    """Aggregate execution counters exposed on SolveResult."""

    tasks_total: int = 0
    tasks_completed: int = 0
    tasks_failed: int = 0
    tasks_pruned: int = 0
    replans: int = 0
    verifications_run: int = 0
    notes_written: int = 0


class SolveResult(BaseModel):
    """Frozen L2 terminal or suspended outcome persisted to ``<run_dir>/result.json``."""

    schema_version: SchemaVersion = "1.0"
    run_id: str
    run_dir: str | None = None
    status: SolveStatus
    solution: Any | None = None
    verification: VerificationResult | None = None
    best_candidate: Any | None = None
    best_verification: VerificationResult | None = None
    pending_inputs: list[InputRequest] = Field(default_factory=list)
    summary: str = ""
    usage: Usage = Field(default_factory=Usage)
    usage_by_role: dict[str, Usage] = Field(default_factory=dict)
    stats: SolveStats = Field(default_factory=SolveStats)
    wall_clock_ms: float = 0.0


class SolverEvent(BaseModel):
    """Semantic L2 lifecycle event streamed to ``<run_dir>/solver_events.jsonl``."""

    schema_version: SchemaVersion = "1.0"
    seq: int
    timestamp: str
    event_type: SolverEventType
    task_id: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)


class LogicalTaskNode(BaseModel):
    """L2 UI-facing logical task node inside ``<run_dir>/graph.json``."""

    id: str
    title: str
    instructions: str
    kind: LogicalTaskKind
    status: TaskStatus
    depends_on: list[str] = Field(default_factory=list)
    summary: str | None = None
    error: str | None = None
    artifact_refs: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class LogicalGraphSnapshot(BaseModel):
    """Frozen L2 projected logical search graph persisted to ``<run_dir>/graph.json``."""

    schema_version: SchemaVersion = "1.0"
    run_id: str
    updated_at: str
    nodes: dict[str, LogicalTaskNode] = Field(default_factory=dict)
