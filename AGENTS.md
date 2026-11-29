# AGENTS.md — ARES (`ares-sdk`) Development Guide

This repository is **ARES (`ares-sdk`)**, an execution runtime and dynamic task-graph solver for verifier-guided reasoning over long and broken contexts.

Before making changes, read the two locked planning documents in `docs/`:
1. **`docs/API_CONTRACT.md`** — Frozen `schema_version = "1.0"` public API contract for L1 (`ares` core) and L2 (`ares.ext.*`).
2. **`docs/MILESTONE_PLAN_AND_TESTS.md`** — Architectural rationale, runtime model, build order, and objective test gates for Milestones 1, 2, and 3.

---

## 1. Architecture & Strict Layer Boundaries

ARES is intentionally split into three layers so L1/L2 internals can iterate aggressively while **L3 interfaces** (web UIs, CLIs, or coding agents like Antigravity / Claude Code) develop in parallel without breaking:

- **L1 (`ares/` core):** Backwards-compatible `v0.2.0` PDA `StateMachine` extended with mutable task graph primitives (`ctx.graph`, declarative `GraphEdit`, `on_dep_failure="deliver"`), `ArtifactStore`, `CheckpointStore`, `Usage`, and `Event`.
  - **Hard rule:** Core `ares/` (`__init__.py`, `types.py`, `store.py`, `machine.py`, `cli.py`) MUST depend **only** on Python 3.11+ stdlib and `pydantic>=2.9.0`.
  - **Forbidden in core `ares/`:** `ares.ext`, `httpx`, `openai`, `google`, `duckdb`, `sql`, `sqlite3`, `fastapi`, `uvicorn`, `numpy`, `pyarrow`, `matplotlib`, or any LLM/RAG/planner/domain concepts. Always verify with `tests/test_boundary_hygiene.py`.
- **L2 (`ares/ext/`):** Reusable headless extensions built on L1 + `ares.ext.llm`:
  - `ares/ext/solver/` — `Solver` facade (`planner_llm` + optional `worker_llm`), `ProblemSpec`, `Verifier` (`CallableVerifier`, `CommandVerifier`), pre-flight `validate()`, `InputRequest`, `SolveResult`, `SolverEvent`, `LogicalGraphSnapshot`, CLI & JSON Schema export.
  - `ares/ext/memory/` — Multi-layer searchable `NoteIndex` / RAG protocol layered over `ArtifactStore` (keeps core `ares` unaware of notes/RAG while preventing monotonic context bloat).
  - `ares/ext/tools/` — Minimal `Tool` protocol + optional reusable tools.
  - Existing extensions: `ares/ext/llm/`, `ares/ext/git.py`, `ares/ext/viz.py`.
- **L3 (Out of Scope for `ares-sdk`):** Do **not** build web apps, interactive intake wizards, or domain-specific UIs inside `ares-sdk`. L3 lives externally and talks to L2 only through the frozen Python API, CLI `--json`, and `<run_dir>` JSON schemas (`result.json`, `graph.json`, `solver_events.jsonl`, `artifacts/`).

---

## 2. Core Design Invariants (Do Not Violate)

1. **Preserve `v0.2.0` Backwards Compatibility:** All existing `StateMachine`, `Spawn`/`Done`/`Suspend`/`Fail`, `join="any"`, `ArtifactStore`, and `CheckpointStore` tests and examples must continue passing unchanged.
2. **Thread-Safe Declarative L1 Graph Mutations:** Handlers execute concurrently in `ThreadPoolExecutor` against read-only snapshots (`ctx.graph`). Never introduce imperative lock-mutating graph APIs on `TaskContext`; return declarative `GraphEdit` ops applied atomically on the main scheduler thread with full DAG cycle rollback and event logging.
3. **Diamond-DAG Safe Orphan Pruning:** `RemoveDep(task_id, dep_id, prune_orphans=True)` may only cancel an upstream branch when **zero** active consumers (`depends_on`, `wait_for`, `continuation_id`) remain and `dep_id != root_task_id`.
4. **Non-Fatal Dependency Delivery Is Opt-In:** Keep `TaskSpec.on_dep_failure = "fail"` as default; support `on_dep_failure = "deliver"` passing `DepOutcome` for replanners and path combiners.
5. **Domain-Agnostic L2 + Fail-Fast Validation:** `ProblemSpec` uses generic `DataSource` descriptors and opaque `Candidate` (JSON or `ArtifactRef`). `validate()` must run synchronously with **0 LLM calls** and **no `<run_dir>` creation** on failure.
6. **Planner/Replanner vs. Worker Scoping:** Internally, `Solver` compiles an L1 `StateMachine` (`plan`, `execute_task`, `ask_user`, `verify`, `replan`). Workers have **local** graph-edit scope (enqueue subtasks with instructions, modify/delete their own deps, publish notes, request user I/O); Planner/Replanner has **global** scope (prune stalled siblings, combine cross-branch paths).
7. **First-Class User I/O (`InputRequest`):** Tasks can represent user questions/I/O via `ask_user` or mid-task `Suspend` without stalling independent parallel branches.
8. **O(1) Bounded Prompt Context:** Never dump raw logs, full datasets, or unbounded note lists into LLM prompts. Spill large payloads to `ArtifactStore` and retrieve bounded top-K hits/rollups via `NoteIndex`.

---

## 3. Repository Map

- `ares/types.py`, `ares/machine.py`, `ares/store.py`, `ares/cli.py`, `ares/__init__.py` — L1 core SDK.
- `ares/ext/llm/` — `LLMClient` protocol, `OpenAICompatClient`, tracing helpers.
- `ares/ext/git.py`, `ares/ext/viz.py` — Git worktree sandbox & interactive HTML trace viewer.
- `docs/SPEC.md` — `v0.2.0` core SDK specification.
- `docs/PLANNER_SWARM_IDEAS.md` — Empirical motivation for asymmetric planner + local small-model worker swarms (`bcl11a_erythroid` stall case).
- `tests/` — Offline test suite (`test_boundary_hygiene.py`, `test_machine_pda.py`, `test_resume_and_suspend.py`, `test_types_and_store.py`, `test_cli.py`, `test_llm_openai_compat.py`, example tests).
- `examples/` — Reference machines (`long_horizon_small_context`, `coarse_to_fine_search`, `codegen_verify_repair`, `repo_fix`, `alphagenome_typo_recovery.py`, `alphagenome_lit_audit`, `alphagenome_reg_design`).

---

## 4. Development & Verification Commands

Run tests offline without triggering package rebuilds:
```bash
# Full offline test suite (preferred when offline or in sandboxes)
.venv/bin/pytest -v

# Or via uv when environment is synced
uv run --offline --no-build-isolation pytest -v

# Boundary hygiene check (MUST pass after every change)
.venv/bin/pytest tests/test_boundary_hygiene.py -v
```

---

## 5. How to Get Started (Build Order)

Follow the milestone sequence in `docs/MILESTONE_PLAN_AND_TESTS.md` and do not declare a milestone complete until every checkbox in its Acceptance Test Gate passes:

1. **Verify baseline:** Run `.venv/bin/pytest -v` and confirm the `v0.2.0` suite is green.
2. **Milestone 1 (Unblock L3):** Implement the frozen L2 Pydantic contract models (`ares/ext/memory/`, `ares/ext/tools/`, `ares/ext/solver/`), `CallableVerifier` + `CommandVerifier`, fail-fast `validate()`, deterministic stub `Solver`, golden JSON Schema snapshots, CLI (`--json`), and `tests/test_solver_contract.py`.
3. **Milestone 2 (L1 Mutable Graph):** Extend `ares/types.py` and `ares/machine.py` with `GraphView`, atomic `GraphEdit` ops, diamond-safe orphan pruning, `on_dep_failure="deliver"`, new lifecycle events, and `tests/test_machine_graph_mutation.py` (including crash/resume replay tests).
4. **Milestone 3 (L2 Solver + GPU Benchmarks):** Wire the real `plan -> execute_task / ask_user / verify -> replan` engine over L1, pass the offline `MockLLMClient` suite (`tests/test_solver_e2e.py`), and run live local-GPU + optional frontier-planner benchmarks tracking pass rate, pruned wasted work, peak prompt size, and `usage_by_role`.
