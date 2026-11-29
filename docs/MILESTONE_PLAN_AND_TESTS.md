# ARES v3 Architecture Handoff, Milestones, & Testing Gates

> **Purpose:** Self-contained handoff brief for continuing ARES development on a GPU machine (paired with [`API_CONTRACT.md`](API_CONTRACT.md)).  
> **Baseline:** ARES `v0.2.0` (`ares-sdk` PDA + Dependency DAG core runtime).

---

## 1. Overarching Goal & Hypothesis

ARES aims to solve open-ended reasoning, engineering, and scientific problems via **verifier-guided search over a dynamic, mutable task graph**:

1. **Inputs:** A natural-language problem statement, pointers to data sources, and an idea of how to verify whether a candidate solution is correct.
2. **Dynamic Task Graph Execution:** A **Planner** initializes a graph of interdependent tasks queued toward a verified terminal state. As tasks run, fail, or discover new constraints, **tasks and replanners dynamically mutate the graph**—adding prerequisite tasks with instructions, modifying or deleting dependencies (where deleting the last consumer of a dependency prunes that line of search), requesting user I/O, periodically replanning, combining partial discoveries across search paths, and sharing intermediate data smartly without blowing up prompt context.
3. **Hypothesis:** Replacing unbounded single-trajectory chat loops with **isolated `O(1)` task frames + blind deterministic verification + mutable graph search + multi-layer shared notes** enables small/local models (optionally paired with a frontier planner) to solve hard, long-horizon problems reliably.

---

## 2. Three-Layer Separation (Why L3 Is Strictly Out of `ares-sdk`)

To allow **parallel development of L3** and **aggressive iteration on L1/L2 internals without breaking L3**, responsibilities are split cleanly:

- **L1 (`ares` core — `ares-sdk`):** Backwards-compatible `v0.2.0` `StateMachine` extended with **mutable task graph primitives**, `ArtifactStore`, `CheckpointStore`, `Usage`, and `Event`. Strictly Python 3.11+ stdlib + `pydantic` only (zero LLM, RAG, SQL, or web imports; guarded by `tests/test_boundary_hygiene.py`).
- **L2 (`ares.ext.*` — `ares-sdk`):** Reusable headless extensions built strictly on L1 + `ares.ext.llm`:
  - `ares.ext.solver` — Public `Solver` facade, `ProblemSpec`, `Verifier` (`CallableVerifier` + `CommandVerifier`), pre-flight `validate()`, `InputRequest`, `SolveResult`, `SolverEvent`, `LogicalGraphSnapshot`, and CLI/JSON-Schema export.
  - `ares.ext.memory` — Multi-layer searchable `NoteIndex` / RAG protocol over `ArtifactStore` (keeps core `ares` unaware of RAG/notes while preventing monotonic context bloat).
  - `ares.ext.tools` — Minimal `Tool` protocol + optional reusable built-in tools (e.g., bounded file/artifact reader, sandboxed code runner).
- **L3 (External — NOT in `ares-sdk`):** Problem-intake wrapper, UI, and verifier codegen. Coding agents (Antigravity, Claude Code) can act as an immediate L3 via Python SDK / CLI `--json` while any CLI or web app is developed in parallel against the frozen `schema_version = "1.0"` L2 contract.

---

## 3. Key Locked-In Design Decisions

See [`API_CONTRACT.md`](API_CONTRACT.md) for full Pydantic data models, protocols, and `<run_dir>` layouts. Summary of locked decisions:

1. **L1 Graph Mutation Model:**
   - Read-only `ctx.graph` (`GraphView`) on `TaskContext` (thread-safe under `ThreadPoolExecutor`).
   - Declarative `GraphEdit` ops (`AddTask`, `UpdateTask`, `AddDep`, `RemoveDep(prune_orphans=True)`, `PruneBranch`) returned in transitions and applied atomically on the main scheduler thread with DAG cycle validation and lifecycle events (`task_updated`, `dep_added`, `dep_removed`, `branch_pruned`).
   - Keep `v0.2.0` default `on_dep_failure="fail"`; add per-task opt-in `on_dep_failure="deliver"` delivering `DepOutcome` so replanners/combiners adapt to failed or pruned branches instead of crashing.
2. **L2 Shared Memory (`NoteIndex`):**
   - Defined strictly in `ares.ext.memory` (not `ares` core).
   - Multi-layer indirection: `Note` carries compact `summary`, `tags`, `task_id` provenance, optional `parent_note_id` rollup hierarchy, and `artifact_refs` pointers into `ArtifactStore`. Bounded `search(..., limit=K)` + `rollup(...)` keeps prompt size `O(1)`.
3. **Domain-Agnostic Inbound Spec + Fail-Fast Validation:**
   - `ProblemSpec` uses generic `DataSource(name, kind, uri, description, metadata)` and opaque `Candidate` (JSON or `ArtifactRef`) so L3 never injects domain dependencies into L2.
   - Synchronous `validate(spec, verifier, tools)` returns structured `ValidationReport` / raises `SpecValidationError` **before** creating a run or calling any LLM, allowing L3 to fix malformed specs/verifiers and retry immediately.
4. **Planner, Replanner, Workers, & User-I/O Inside L2:**
   - `Solver` accepts `planner_llm` + optional `worker_llm` (defaults to `planner_llm`), `tools`, optional `note_index`, and `SolverConfig`.
   - Internally, `Solver` compiles and runs an L1 `StateMachine` with states:
     - `plan` / `replan` (`planner_llm`): **Global** graph-edit scope—initial decomposition, pruning stalled sibling branches, combining partial paths via `ctx.graph` + `NoteIndex`, and `O(1)` tail-call replanning with `on_dep_failure="deliver"`.
     - `execute_task` (`worker_llm` + `tools` + `NoteIndex`): **Local** graph-edit scope—can enqueue child/prerequisite tasks with instructions, modify/delete its **own** dependencies (`prune_orphans=True`), publish notes, submit candidates to `verify`, and request user I/O.
     - `ask_user` (zero LLM): First-class user I/O / clarification task emitting `InputRequest` + L1 `Suspend(..., complete_on_resume=True)` so independent parallel branches keep running while awaiting user answers (or resolved synchronously if L3 supplies `on_input_request`).
     - `verify` (deterministic): Runs `Verifier.verify(...)`; on `passed=True`, prunes remaining active search branches and emits the verified `SolveResult`.
5. **Insulated L2 Output & Control Contract:**
   - `result.json` (`SolveResult` with `schema_version="1.0"`, distinguishing verified `solution` from `best_candidate` near-miss, `pending_inputs`, and `usage_by_role`).
   - `graph.json` (`LogicalGraphSnapshot`) and `solver_events.jsonl` (`SolverEvent`) insulate L3 UIs from L1 `state.json`/`events.jsonl` internals.
   - `Solver.resume(run_dir, resume_inputs=..., guidance=..., budget=..., verifier=...)` wakes `suspended` runs **and** continues `unverified` or `budget_exceeded` runs without re-executing completed work.
   - CLI (`validate`, `solve`, `resume`, `schema` with `--json`) + exported JSON Schemas for non-Python L3s and coding agents.

---

## 4. Milestones & Objective Testing Gates

> **Offline pytest note:** If running without internet access, invoke `.venv/bin/pytest` (or `uv run --offline --no-build-isolation pytest`) so `uv` does not attempt an online `hatchling` build fetch.

### Milestone 1 — Frozen L2 Contract, Pre-Flight Validation, & JSON Schemas
**Goal:** Unblock parallel L3 development immediately against stable Python types, CLI `--json`, and `<run_dir>` artifacts.

**Deliverables:**
- `ares/ext/memory/` (`Note`, `NoteHit`, `NoteIndex` protocol + default JSONL keyword/rollup index)
- `ares/ext/tools/` (`Tool`, `ToolContext`, `ToolResult` protocol)
- `ares/ext/solver/` (`ProblemSpec`, `DataSource`, `VerificationResult`, `Verifier`, `CallableVerifier`, `CommandVerifier`, `ValidationIssue`, `ValidationReport`, `SpecValidationError`, `validate()`, `InputRequest`, `SolverConfig`, `CancelToken`, `SolveResult`, `SolverEvent`, `LogicalGraphSnapshot`, deterministic stub/mock `Solver`, CLI + JSON Schema exporter)

**Acceptance Test Gates (`tests/test_solver_contract.py` + `tests/test_boundary_hygiene.py`):**
- [ ] **Golden JSON Schema Snapshots:** `.model_json_schema()` for `ProblemSpec`, `ValidationReport`, `InputRequest`, `SolveResult`, `SolverEvent`, and `LogicalGraphSnapshot` matches committed golden schemas (breaking schema edits fail CI).
- [ ] **Fail-Fast Validation Matrix:** `validate()` catches missing `file`/`dir` data sources, duplicate tool names, invalid tool JSON schemas, missing/non-executable `CommandVerifier`, and malformed smoke-probe output with exact `ValidationIssue.code` values—asserting **0 LLM calls** and **no `<run_dir>` created** on failure.
- [ ] **`CommandVerifier` Subprocess Suite:** Exit-code mode, structured JSON stdout mode (`passed`, `score`, `diagnostics`), timeout handling, and large candidate handoff via `ArtifactStore`.
- [ ] **Stub Solver Bundle Conformance (L3 Litmus Test):** Exercise all 5 statuses (`verified`, `unverified` with `solution is None` and `best_candidate` set, `suspended` with `pending_inputs` $\rightarrow$ `resume()` $\rightarrow$ `verified`, `failed`, `budget_exceeded`). A standalone consumer test reading **only** `<run_dir>/result.json`, `graph.json`, `solver_events.jsonl`, and `artifacts/` (zero imports from solver internals) validates full reconstruction.
- [ ] **CLI `--json` & Boundary Hygiene:** `validate`, `solve`, `resume`, `schema` output strict JSON on stdout with deterministic exit codes (`0` ok, `2` validation error); `tests/test_boundary_hygiene.py` passes untouched (`import ares` never imports `ares.ext`).

---

### Milestone 2 — L1 Mutable Task Graph Engine (`ares` Core)
**Goal:** Upgrade `StateMachine` in `ares/types.py` and `ares/machine.py` with atomic, thread-safe, crash-safe graph mutations while keeping 100% `v0.2.0` backwards compatibility.

**Deliverables:**
- `TaskSnapshot`, `GraphView` (`ctx.graph`)
- `GraphEdit` (`AddTask`, `UpdateTask`, `AddDep`, `RemoveDep`, `PruneBranch`) + `graph_edits` support on transitions
- `DepFailurePolicy` (`"fail" | "deliver"`), `DepOutcome`, and `TaskSpec.on_dep_failure`
- New L1 `EventType`s (`task_updated`, `dep_added`, `dep_removed`, `branch_pruned`)

**Acceptance Test Gates (`tests/test_machine_graph_mutation.py` + full existing `tests/`):**
- [ ] **Zero Regression:** Every existing `v0.2.0` test module and example passes unmodified.
- [ ] **Core Mutation & Diamond-DAG Pruning:**
  - `ctx.graph` is immutable and accurately reflects live statuses, deps, and errors.
  - `AddTask` + `AddDep` delays an existing `pending` downstream task until the injected prerequisite completes.
  - `UpdateTask` modifies `input`/`metadata` on `pending` tasks and cleanly rejects `running`/`done` targets.
  - **Single-consumer `RemoveDep(..., prune_orphans=True)`:** cancels unreferenced upstream subtree (`status="cancelled"`, emits `dep_removed` + `branch_pruned`) and unblocks the downstream task.
  - **Shared-consumer Diamond DAG:** when both Task B and Task C depend on Task A, removing B $\rightarrow$ A does **not** cancel A; only removing the last active consumer prunes A.
  - `PruneBranch` cancels an active subtree without affecting unrelated siblings.
- [ ] **Atomicity & Same-Wave Concurrency:**
  - A `graph_edits` batch containing valid edits plus a cycle-inducing `AddDep` rolls back the **entire** batch atomically.
  - Conflicting edits emitted by two parallel tasks in the same wave resolve deterministically on the main scheduler thread with valid DAG invariants preserved.
- [ ] **`on_dep_failure="deliver"`:** Default `"fail"` still cascades failures; opt-in `"deliver"` waits for all dependencies to reach terminal status (`done | failed | cancelled`), passes structured `DepOutcome`s, and allows spawning recovery paths.
- [ ] **Crash/Resume After Mutation:** Inject a simulated mid-wave crash into `state.json` after `AddTask` + `RemoveDep` + orphan prune; `StateMachine.resume(run_dir)` preserves pruned `cancelled` branches and mutated edges without re-running `done` tasks.
- [ ] **Budget Enforcement:** `AddTask` enforces `RunBudget.max_tasks` and `max_depth`.

---

### Milestone 3 — L2 Dynamic Solver, `NoteIndex`, & GPU Live-LLM Benchmarks
**Goal:** Implement the real L2 Planner/Worker/Replanner engine over L1's mutable graph and validate the scientific hypothesis on both offline mocks and live GPU models.

**Deliverables:**
- Full `Solver` implementation (`plan`, `execute_task`, `ask_user`, `verify`, `replan` over L1 `StateMachine`)
- Reusable tools in `ares/ext/tools/` (bounded file/artifact reader, optional sandboxed code executor)
- Pluggable `NoteIndex` implementations in `ares/ext/memory/` (default JSONL index + optional BM25 / embedding RAG backend)
- Live-LLM benchmark harness (local GPU model worker + optional frontier planner)

**Acceptance Test Gates:**
1. **Deterministic Offline Suite (`tests/test_solver_e2e.py`, `MockLLMClient`, `< 5s`):**
   - [ ] **In-task Enqueue & Pruning:** Worker hits a dead end, enqueues a prerequisite task with instructions, deletes its dead dependency (confirming orphan prune), and reaches `"verified"`.
   - [ ] **Cross-Branch `NoteIndex` + Path Combining + `O(1)` Context:** Branch A and Branch B each uncover half the answer and publish `Note`s referencing `ArtifactRef`s; `replan` searches `NoteIndex`, combines both into a verified candidate—while asserting **every LLM prompt stays below a strict max-token ceiling** even with 100+ notes and `rollup()` active.
   - [ ] **Parallel User-I/O (`InputRequest`):** Branch A enqueues `ask_user` while Branch B runs to completion; verify Branch B finishes *before* `solve()` returns `status="suspended"` with `pending_inputs`, and `resume(run_dir, resume_inputs=...)` completes Branch A to `"verified"`.
   - [ ] **Continue Exhausted Run:** Hit `budget_exceeded` (yielding `best_candidate`), then call `resume(run_dir, guidance=..., budget=...)` and reach `"verified"` without re-running completed tasks.
   - [ ] **Mutation Scope Guardrail:** Rogue mock worker attempting to prune an unrelated sibling branch is rejected by L2 worker policy; `replan` executes the global prune cleanly.
2. **GPU Live-LLM Hypothesis Benchmarks (Opt-in):**
   - [ ] Evaluate **Local-only** vs. **Static fixed-branch PDA** vs. **ARES Dynamic Solver (Asymmetric Planner + Local GPU Worker Swarm)** on problems where static pipelines stall (e.g., `bcl11a_erythroid` motif fixation from `docs/PLANNER_SWARM_IDEAS.md` and a multi-step data/code verification task).
   - [ ] Track and compare: **verification pass rate, pruned wasted tasks, peak prompt tokens per task, wall clock, and planner vs. worker token/cost split** via `SolveResult.usage_by_role` and `SolveResult.stats`.
