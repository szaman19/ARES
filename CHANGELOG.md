# Changelog

All notable changes to `ares-sdk` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **L1 Mutable Task Graph Primitives (`ares`)**:
  - Read-only per-wave `GraphView` (`ctx.graph`, `TaskSnapshot`) for thread-safe graph inspection.
  - Declarative `GraphEdit` ops (`AddTask`, `UpdateTask`, `AddDep`, `RemoveDep`, `PruneBranch`) applied atomically on the main scheduler thread with DAG cycle rollback, budget enforcement, and diamond-DAG-safe orphan pruning.
  - Opt-in `TaskSpec.on_dep_failure = "deliver"` delivering structured `DepOutcome` payloads (`done | failed | cancelled`) for replanners and combiners.
  - New lifecycle events: `task_updated`, `dep_added`, `dep_removed`, and `branch_pruned`.
- **L2 Dynamic Solver & Frozen `schema_version = "1.0"` Contract (`ares.ext.solver`)**:
  - `Solver` (`planner_llm` + optional smaller `worker_llm`) compiling `plan -> execute_task / ask_user / verify -> replan` onto the L1 `StateMachine`, with `solve()`, `resume()`, `InputRequest`, `CancelToken`, and unit-testable step protocols/compilers (`PlanDecision`, `WorkerAction`, `ReplanDecision`, `compile_plan_to_tasks`, `validate_worker_scope`).
  - Deterministic `Verifier` protocol with built-in `CallableVerifier` and `CommandVerifier` (`exit_code`, `json`, `exit_code_or_json`, timeouts, large candidate/diagnostics handoff via `ArtifactStore`).
  - Synchronous pre-flight `validate()` returning `ValidationReport` / raising `SpecValidationError` with zero LLM calls and no `<run_dir>` creation on failure.
  - Insulated `<run_dir>` projections (`result.json`, `graph.json`, `solver_events.jsonl`), `ares-solve` CLI (`validate`, `solve`, `resume`, `schema`), and golden JSON Schema export.
- **L2 Memory & Opt-in Built-in Tools (`ares.ext.memory`, `ares.ext.tools`)**:
  - Multi-layer `NoteIndex` protocol and persistent `JsonlNoteIndex` with keyword/tag search and hierarchical `rollup()`.
  - `Tool` protocol (`ToolContext`, `ToolResult`) and O(1)-bounded opt-in tools: `FunctionTool`, `ReadArtifactTool`, `ReadFileTool`, `ListDirTool`, `SearchTextTool`, `PythonExecTool`, and `SearchNotesTool`.
- **Visualizer & Examples**:
  - `ares.ext.viz` support for `Solver` bundles (`result.json`, `graph.json`, `solver_events.jsonl`) and L1 graph-mutation events.
  - `examples/dynamic_solver/` quickstart and AlphaGenome reference examples (`examples/alphagenome_typo_recovery.py`, `examples/alphagenome_lit_audit/`, `examples/alphagenome_reg_design/`).

## [0.2.0] - 2026-11-26

### Added
- **Core State Machine SDK (`ares`)**:
  - Pushdown Automaton + Dependency DAG runtime (`StateMachine`, `TaskContext`) with `Spawn`, `Done`, `Suspend`, and `Fail` transitions, tail-call `then` continuations, `join="any"` competitive racing with recursive subtree cancellation, and `RunBudget` (`max_tasks`, `max_inline_bytes`, `max_tokens`, `max_cost_usd`).
  - Out-of-line `ArtifactStore` with auto-spilling and bounded slice reads (`read_slice`), plus atomic wave-level `CheckpointStore` for crash recovery and suspend/resume.
  - Typed `ares/__init__.py` exports, `__version__`, and PEP 561 `py.typed` marker.
- **CLI (`ares`)**:
  - `run`, `resume`, `inspect` (with `--tree` and `--tail`), `artifact` slice reader, and `--version`.
- **Optional Reusable Extensions (`ares.ext`)**:
  - `ares.ext.llm`: OpenAI-compatible client (`OpenAICompatClient`), schema-validated retries, and local-LLM observability/tracing (`ares.ext.llm.tracing`).
  - `ares.ext.git`: Isolated `GitWorktreeSandbox` helper for patch generation and verification.
  - `ares.ext.viz`: Self-contained interactive HTML slide-deck and DAG trace visualizer.
- **Examples**:
  - `examples/long_horizon_small_context/`, `examples/coarse_to_fine_search/`, `examples/codegen_verify_repair/`, and `examples/repo_fix/`.
