# ARES Public API Contract (L1 Core + L2 Reusable Extensions)

> **Status:** Locked Draft (`schema_version = "1.0"`)  
> **Scope:** Defines the stable public boundaries for **L1 (`ares` core)** and **L2 (`ares.ext.*`)** so that **L3 interfaces** (coding agents like Antigravity or Claude Code, CLIs, notebooks, or web apps) can be developed in parallel while L1/L2 internals evolve freely.

---

## 1. Architecture & Layer Boundaries

ARES separates execution, dynamic planning, and user-facing problem formulation into three strict layers:

| Layer | Package / Location | Responsibility | Allowed Dependencies |
| :--- | :--- | :--- | :--- |
| **L1: Execution Kernel** | `ares` (`types.py`, `store.py`, `machine.py`, `cli.py`) | Backwards-compatible `v0.2.0` PDA `StateMachine` extended with **mutable task graph primitives**, `ArtifactStore`, `CheckpointStore`, `Usage`, and `Event`. Zero LLM, RAG, or planner concepts. | Python 3.11+ stdlib + `pydantic>=2.9.0` (enforced by `tests/test_boundary_hygiene.py`) |
| **L2: Dynamic Solver & Reusable Extensions** | `ares.ext.*` (`solver`, `memory`, `tools`, `llm`, `git`, `viz`) | High-level `Solver` facade, dynamic Planner/Replanner/Worker states, `Verifier` & `Tool` protocols, multi-layer `NoteIndex` (RAG), pre-flight validation, and insulated L2 output/event projections. | L1 (`ares`) + optional extras (`httpx`, etc.) |
| **L3: Problem Wrapper & UI** | External repo, app, CLI wizard, or coding-agent skill (e.g., Antigravity / Claude Code) | Natural-language problem intake, data inspection, verifier codegen, live graph rendering, and user-I/O prompting. | Consumes L2 Python API, CLI `--json`, and `<run_dir>` JSON schemas **only** |

### Compatibility Invariant
- **L3 MUST only depend on the L2 public API (`ProblemSpec`, `Verifier`, `Tool`, `NoteIndex`, `Solver`, `SolveResult`, `SolverEvent`, `InputRequest`, `ValidationReport`) and the L2 `<run_dir>` projection (`result.json`, `graph.json`, `solver_events.jsonl`, `artifacts/`).**
- **L1/L2 internals** (how logical tasks map to L1 `StateMachine` frames, replanning triggers, branch-combining heuristics, prompt formats, and retry policies) may change aggressively as long as the frozen L2 input/output/event schemas remain backwards-compatible within `schema_version = "1.0"`.

---

## 2. L1 Core Contract Additions (`ares`)

All existing `v0.2.0` APIs documented in [`docs/SPEC.md`](SPEC.md) remain backwards-compatible. L1 adds four capabilities to support mutable task graphs:

### 2.1 Read-Only Graph Inspection (`ctx.graph`)
`TaskContext` exposes an immutable snapshot of the live graph at the start of the task's wave:

```python
class TaskSnapshot(BaseModel, frozen=True):
    id: str
    state: str
    status: TaskStatus
    parent_id: str | None
    depth: int
    depends_on: tuple[str, ...]
    error: str | None
    metadata: dict[str, Any]
    has_output: bool

class GraphView:
    def get(self, task_id: str) -> TaskSnapshot | None: ...
    def tasks(self, *, status: TaskStatus | None = None, state: str | None = None) -> list[TaskSnapshot]: ...
    def dependents(self, task_id: str) -> list[TaskSnapshot]: ...
    def dependencies(self, task_id: str) -> list[TaskSnapshot]: ...
```
- Handlers remain thread-safe under `ThreadPoolExecutor` because `ctx.graph` is read-only.

### 2.2 Declarative Graph Edits (`GraphEdit`)
Instead of imperative locked mutations from worker threads, handlers return **declarative graph edits** applied atomically on the main scheduler thread after wave collection, with full DAG cycle validation and event logging:

```python
class AddTask(BaseModel):
    op: Literal["add_task"] = "add_task"
    spec: TaskSpec
    parent_id: str | None = None

class UpdateTask(BaseModel):
    op: Literal["update_task"] = "update_task"
    task_id: str
    input: dict[str, Any] | None = None          # shallow merge / replace on pending tasks
    metadata: dict[str, Any] | None = None

class AddDep(BaseModel):
    op: Literal["add_dep"] = "add_dep"
    task_id: str                                 # must be pending or waiting
    dep_id: str

class RemoveDep(BaseModel):
    op: Literal["remove_dep"] = "remove_dep"
    task_id: str
    dep_id: str
    prune_orphans: bool = True                   # auto-cancel upstream branch if no active consumers remain

class PruneBranch(BaseModel):
    op: Literal["prune_branch"] = "prune_branch"
    task_id: str
    reason: str = "pruned"

GraphEdit = Annotated[
    AddTask | UpdateTask | AddDep | RemoveDep | PruneBranch,
    Field(discriminator="op"),
]
```
- `Done`, `Spawn`, and `Fail` transitions accept an optional `graph_edits: list[GraphEdit] = []` field (or a dedicated `Mutate(graph_edits=[...], then=...)` transition if a task yields edits without completing).
- **Atomicity & Validation:** All edits in a transition are validated against the candidate DAG before committing. Any cycle or invalid target fails cleanly without leaving a half-mutated graph.
- **Orphan Pruning (`RemoveDep(..., prune_orphans=True)`):** When removing `dep_id` leaves `dep_id` with zero remaining active consumers (`depends_on`, `wait_for`, or `continuation_id`) and `dep_id != root_task_id`, L1 recursively cancels that unreferenced search subtree (`status="cancelled"`).

### 2.3 Configurable Dependency Failure Semantics
```python
DepFailurePolicy = Literal["fail", "deliver"]
```
- `TaskSpec.on_dep_failure: DepFailurePolicy = "fail"` (default preserves `v0.2.0` behavior: any `"failed"` or `"cancelled"` dependency immediately fails downstream pending tasks).
- When `on_dep_failure == "deliver"`, a task becomes ready once every dependency reaches a **terminal** status (`"done" | "failed" | "cancelled"`).
- Failed or cancelled dependencies are delivered to the handler in `deps[dep_id]` as a structured `DepOutcome` (or inspected via `ctx.graph`), allowing replanners and combiners to adapt rather than crash:

```python
class DepOutcome(BaseModel, frozen=True):
    task_id: str
    status: Literal["done", "failed", "cancelled"]
    output: Any = None
    error: str | None = None
```

### 2.4 New L1 Lifecycle Events
Extend `EventType` in `ares/types.py` with:
- `"task_updated"`
- `"dep_added"`
- `"dep_removed"`
- `"branch_pruned"`

---

## 3. L2 Inbound Contracts (`ares.ext.*`)

L2 remains strictly domain-agnostic: it never imports L3 domain libraries or requires L3-specific Python candidate classes.

### 3.1 Problem Specification (`ares.ext.solver`)

```python
class DataSource(BaseModel):
    name: str
    kind: str = "file"                           # e.g. "file", "dir", "uri", "artifact", "custom"
    uri: str                                     # filesystem path, URI, or ArtifactRef.ref_id
    description: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)

class ProblemSpec(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    goal: str                                    # natural-language problem statement
    constraints: list[str] = Field(default_factory=list)
    data_sources: list[DataSource] = Field(default_factory=list)
    context_artifacts: list[ArtifactRef] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
```
- **`Candidate`:** Any JSON-serializable payload or compact `ArtifactStore` handle (`{__ares_ref__: ...}`).

### 3.2 Verifier Protocol & Adapters (`ares.ext.solver`)

```python
class VerificationResult(BaseModel):
    passed: bool
    score: float | None = None                   # optional scalar progress signal (higher is better)
    diagnostics: str | dict[str, Any] = ""       # bounded failure/repair feedback
    artifacts: list[ArtifactRef] = Field(default_factory=list)

class VerifyContext:
    store: ArtifactStore
    run_dir: Path | None
    problem: ProblemSpec

@runtime_checkable
class Verifier(Protocol):
    def check_ready(self) -> list[ValidationIssue]:
        """Lightweight pre-flight check (no LLM calls, no heavy search work)."""
        ...

    def verify(self, candidate: Any, ctx: VerifyContext) -> VerificationResult:
        """Deterministically evaluate a candidate solution."""
        ...
```

Two built-in adapters ship in `ares.ext.solver`:
1. **`CallableVerifier(fn, *, ready_check=None, smoke_candidate=None)`** — wraps a Python function `(candidate, ctx) -> VerificationResult`.
2. **`CommandVerifier(command, *, cwd=None, timeout_s=60.0, env=None, result_mode="exit_code_or_json")`** — passes the candidate (via temp file path or stdin JSON) to an external script/command (e.g., `pytest`, a generated Python verifier) and parses `VerificationResult` from JSON stdout or exit code + bounded stderr/stdout.

### 3.3 Pre-Flight Conformance Validation (`ares.ext.solver`)
Allows L3 (especially coding agents or UIs) to catch malformed specs, missing files, invalid tool schemas, or broken verifier scripts **before** starting a run or spending tokens, without injecting L3 domain dependencies into L2:

```python
class ValidationIssue(BaseModel):
    code: str                                    # e.g. "missing_data_source", "verifier_not_executable", "invalid_schema"
    path: str                                    # dotted field path, e.g. "data_sources[0].uri"
    message: str
    severity: Literal["error", "warning"] = "error"

class ValidationReport(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    ok: bool
    issues: list[ValidationIssue] = Field(default_factory=list)

class SpecValidationError(ValueError):
    def __init__(self, report: ValidationReport) -> None: ...
```
- `validate(spec, verifier, tools=()) -> ValidationReport` performs:
  1. Pydantic structural validation on `ProblemSpec`.
  2. Pure-stdlib existence/readability checks for `kind in {"file", "dir"}` data sources.
  3. Tool name uniqueness and JSON Schema sanity checks.
  4. `verifier.check_ready()` (e.g., command binary/script exists, optional smoke probe returns a valid `VerificationResult`).

### 3.4 Minimal Tool Protocol (`ares.ext.tools`)

```python
class ToolResult(BaseModel):
    ok: bool
    output: Any = None                           # auto-spilled via ArtifactStore if > max_inline_bytes
    error: str | None = None
    artifacts: list[ArtifactRef] = Field(default_factory=list)

class ToolContext:
    store: ArtifactStore
    task_id: str
    run_dir: Path | None

@runtime_checkable
class Tool(Protocol):
    name: str
    description: str
    parameters_schema: dict[str, Any]            # JSON Schema for `args`

    def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult: ...
```
- Optional reusable built-in tools (such as bounded file/artifact readers or sandboxed code runners) live in `ares.ext.tools` and are opted into explicitly via `Solver(..., tools=[...])`.

### 3.5 Searchable Multi-Layer Notes / RAG Protocol (`ares.ext.memory`)
Lives strictly in L2 (`ares.ext.memory`), layered over L1's `ArtifactStore` to support monotonically growing cross-branch discoveries with bounded `O(1)` retrieval:

```python
class Note(BaseModel):
    note_id: str
    title: str
    summary: str                                 # compact bounded text
    tags: list[str] = Field(default_factory=list)
    task_id: str | None = None                   # provenance
    parent_note_id: str | None = None            # multi-layer rollup / hierarchy
    artifact_refs: list[str] = Field(default_factory=list)  # pointers into ArtifactStore
    metadata: dict[str, Any] = Field(default_factory=dict)

class NoteHit(BaseModel):
    note: Note
    score: float

@runtime_checkable
class NoteIndex(Protocol):
    def put(self, note: Note) -> Note: ...
    def get(self, note_id: str) -> Note | None: ...
    def search(
        self,
        query: str,
        *,
        tags: list[str] | None = None,
        limit: int = 5,
    ) -> list[NoteHit]: ...
    def rollup(self, note_ids: list[str], summary_note: Note) -> Note: ...
```
- Ships with a lightweight persistent default index (JSONL-backed keyword/tag + hierarchy lookup in `<run_dir>/notes.jsonl`) while allowing BM25, embedding/vector RAG, or LLM-compacted summary trees to be injected without changing the API.

---

## 4. L2 Solver Facade, Control Plane, & User-Input Tasks (`ares.ext.solver`)

### 4.1 Solver Facade

```python
class SolverConfig(BaseModel):
    budget: RunBudget = Field(default_factory=RunBudget)
    max_concurrent: int = 4
    max_replans: int = 10
    replan_interval_tasks: int | None = None     # optional periodic replan cadence
    validate_before_run: bool = True

class CancelToken:
    def cancel(self, reason: str = "cancelled_by_caller") -> None: ...
    @property
    def is_cancelled(self) -> bool: ...

class Solver:
    def __init__(
        self,
        *,
        planner_llm: LLMClient,
        worker_llm: LLMClient | None = None,     # defaults to planner_llm
        tools: Sequence[Tool] = (),
        note_index: NoteIndex | None = None,
        config: SolverConfig | None = None,
    ) -> None: ...

    def validate(self, spec: ProblemSpec, verifier: Verifier) -> ValidationReport: ...

    def solve(
        self,
        spec: ProblemSpec,
        verifier: Verifier,
        *,
        run_dir: str | Path | None = None,
        on_event: Callable[[SolverEvent], None] | None = None,
        on_input_request: Callable[[InputRequest], Any] | None = None,
        cancel_token: CancelToken | None = None,
    ) -> SolveResult: ...

    def resume(
        self,
        run_dir: str | Path,
        *,
        resume_inputs: dict[str, Any] | None = None,
        guidance: str | None = None,             # extra steering instructions for replanning
        budget: RunBudget | None = None,         # optionally extend budget on exhausted runs
        verifier: Verifier | None = None,        # required for CallableVerifier; optional override
        on_event: Callable[[SolverEvent], None] | None = None,
        on_input_request: Callable[[InputRequest], Any] | None = None,
        cancel_token: CancelToken | None = None,
    ) -> SolveResult: ...
```
- `resume()` handles **both**:
  1. Waking `suspended` runs (supplying answers to pending `InputRequest`s or crash recovery), and
  2. Continuing `unverified` or `budget_exceeded` runs with additional `guidance`, a refined `verifier`, or an expanded `budget`.

### 4.2 First-Class User-Input / Clarification Tasks (`InputRequest`)
Tasks in the dynamic graph may represent user questions or external I/O rather than LLM execution:

```python
class InputRequest(BaseModel):
    request_id: str                              # matches L1 Suspend.resume_key
    task_id: str                                 # logical task awaiting this input
    prompt: str                                  # question or I/O prompt for the user / L3
    kind: Literal["text", "choice", "file", "json"] = "text"
    choices: list[str] | None = None
    input_schema: dict[str, Any] | None = None   # optional JSON Schema when kind == "json"
    default: Any = None
    required: bool = True
```
- **Two supported patterns:**
  1. *Enqueued `ask_user` task:* The planner or a worker task enqueues a dedicated user-I/O task as a dependency. Independent parallel branches continue executing while dependent tasks wait for the answer.
  2. *Mid-task clarification:* A worker task emits an `InputRequest` and pauses via L1 `Suspend(reason=..., resume_key=request_id)`, resuming in place once answered.
- If `on_input_request` is provided, L2 may resolve the request synchronously in-process; otherwise it suspends cleanly and exposes all open requests in `SolveResult.pending_inputs` and `SolverEvent(event_type="input_requested")`.

### 4.3 Internal Runtime Model & Mutation Scoping *(Non-Contractual Internal Architecture)*
Internally, `Solver` compiles and executes an L1 `StateMachine` with states including `plan`, `execute_task`, `verify`, `ask_user`, and `replan`:
- **Planner / Replanner (`plan`, `replan`):** Uses `planner_llm`, reads `ctx.graph` + `NoteIndex`, holds **global** graph-edit scope (initial decomposition, pruning stalled sibling branches, combining/merging discoveries across paths, spawning subsequent waves via `O(1)` tail-call loops, with `on_dep_failure="deliver"`).
- **Worker (`execute_task`):** Uses `worker_llm` + `tools` + `NoteIndex`, holds **local** graph-edit scope (enqueue child/prerequisite tasks with instructions, modify/delete its **own** dependencies with `prune_orphans=True`, publish notes, submit candidates to `verify`, and request user I/O via `InputRequest`).
- **Verifier (`verify`):** Deterministic state executing `Verifier.verify(...)`. On `passed=True`, triggers global pruning of remaining active search branches and pops the verified `SolveResult`.

> Because this internal state layout is encapsulated behind `Solver`, L2 can freely evolve from wave-based replanning to asynchronous trigger-based replanning without affecting L3.

---

## 5. Frozen Output, On-Disk Bundle, & CLI Contract

### 5.1 `SolveResult` (`<run_dir>/result.json`)

```python
SolveStatus = Literal["verified", "unverified", "suspended", "failed", "budget_exceeded"]

class SolveStats(BaseModel):
    tasks_total: int = 0
    tasks_completed: int = 0
    tasks_failed: int = 0
    tasks_pruned: int = 0
    replans: int = 0
    verifications_run: int = 0
    notes_written: int = 0

class SolveResult(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    run_id: str
    run_dir: str | None = None
    status: SolveStatus
    solution: Any | None = None                  # populated ONLY when status == "verified"
    verification: VerificationResult | None = None
    best_candidate: Any | None = None            # closest scored near-miss when unverified/budget_exceeded
    best_verification: VerificationResult | None = None
    pending_inputs: list[InputRequest] = Field(default_factory=list)
    summary: str = ""
    usage: Usage = Field(default_factory=Usage)
    usage_by_role: dict[str, Usage] = Field(default_factory=dict)  # e.g. "planner", "worker"
    stats: SolveStats = Field(default_factory=SolveStats)
    wall_clock_ms: float = 0.0
```

### 5.2 Semantic `SolverEvent` Stream (`<run_dir>/solver_events.jsonl`)
Insulates L3 live UIs from L1 internal task frames:

```python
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

class SolverEvent(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    seq: int
    timestamp: str
    event_type: SolverEventType
    task_id: str | None = None                   # logical L2 task ID
    payload: dict[str, Any] = Field(default_factory=dict)
```

### 5.3 Projected Logical Graph (`<run_dir>/graph.json`)
Atomically updated alongside checkpoints so any L3 UI can render the current logical search graph without reading raw L1 `state.json`:

```python
class LogicalTaskNode(BaseModel):
    id: str
    title: str
    instructions: str
    kind: Literal["plan", "work", "verify", "user_input", "replan", "combine"]
    status: TaskStatus
    depends_on: list[str] = Field(default_factory=list)
    summary: str | None = None
    error: str | None = None
    artifact_refs: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

class LogicalGraphSnapshot(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    run_id: str
    updated_at: str
    nodes: dict[str, LogicalTaskNode] = Field(default_factory=dict)
```

### 5.4 `<run_dir>` Directory Layout

```text
<run_dir>/
  result.json           # [Public L2] Frozen SolveResult snapshot
  graph.json            # [Public L2] Projected LogicalGraphSnapshot
  solver_events.jsonl   # [Public L2] Append-only semantic SolverEvent stream
  notes.jsonl           # [Public L2] Default NoteIndex storage (when file-backed)
  artifacts/            # [Shared]    Content-addressed ArtifactStore blobs + index.json
  state.json            # [Internal L1] StateMachine checkpoint (for crash recovery & ares.ext.viz)
  events.jsonl          # [Internal L1] Raw StateMachine lifecycle events
```

### 5.5 CLI & JSON Schema Export Surface
To support coding agents (Antigravity, Claude Code) and non-Python L3 frontends while preserving `tests/test_boundary_hygiene.py` (core `ares` never statically imports `ares.ext`):

- **CLI Entry Point** (`python -m ares.ext.solver` and optional `ares-solve` console script, or lazily dispatched `ares solve` subcommand):
  - `validate <problem.json> --verifier-cmd "<cmd>" [--json]` $\rightarrow$ prints `ValidationReport` JSON, exits `0` if `ok` else `2`.
  - `solve <problem.json> --verifier-cmd "<cmd>" --run-dir <dir> [--planner-base-url ...] [--planner-model ...] [--worker-base-url ...] [--worker-model ...] [--json]` $\rightarrow$ runs `Solver.solve(...)` and prints `SolveResult` JSON.
  - `resume <run_dir> [--provide KEY=JSON ...] [--guidance "..."] [--max-tasks N] [--verifier-cmd "<cmd>"] [--json]` $\rightarrow$ runs `Solver.resume(...)` and prints `SolveResult` JSON.
  - `schema [--out-dir <dir>]` $\rightarrow$ exports JSON Schemas (`.model_json_schema()`) for `ProblemSpec`, `ValidationReport`, `InputRequest`, `SolveResult`, `SolverEvent`, and `LogicalGraphSnapshot`.

---

## 6. Recommended Build Order (Unlocking Parallel L3 Work First)

1. **Milestone 1 — Frozen Contract Models & JSON Schemas:** Implement the typed Pydantic models, protocols (`Verifier`, `Tool`, `NoteIndex`), `validate()`, JSON Schema exporter, and a deterministic mock/stub `Solver` that emits valid `result.json` / `graph.json` / `solver_events.jsonl`. *(Immediately unblocks parallel L3 development—skills, CLI, or web UI!)*
2. **Milestone 2 — L1 Mutable Task Graph (`ares` core):** Implement `GraphView` (`ctx.graph`), declarative `GraphEdit` transitions (`AddTask`, `UpdateTask`, `AddDep`, `RemoveDep(prune_orphans=True)`, `PruneBranch`), `on_dep_failure="deliver"`, cycle checks, and crash/resume tests.
3. **Milestone 3 — L2 Dynamic Solver & `NoteIndex` (`ares.ext.solver`, `ares.ext.memory`, `ares.ext.tools`):** Wire `plan -> execute_task / ask_user / verify -> replan` on top of L1's mutable graph, prove it on offline + local-LLM benchmarks, and iterate on replanning/combining heuristics behind the frozen contract.
