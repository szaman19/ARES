"""Unit-test-style live LLM capability tests for ARES task-graph planning and tool calling.

Opt-in only: skipped during offline test runs unless ``ARES_LIVE_BASE_URL`` is set.
Example:
    ARES_LIVE_BASE_URL=http://localhost:11434/v1 ARES_LIVE_MODEL=qwen3.8:latest \
        .venv/bin/pytest tests/test_llm_unit_capabilities.py -v -s
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import pytest

from ares import Done, GraphView, StateMachine, Task, TaskContext, TaskSnapshot, TaskSpec
from ares.ext.llm import OpenAICompatClient
from ares.ext.memory import JsonlNoteIndex, Note, NoteHit
from ares.ext.solver import (
    CommandVerifier,
    DataSource,
    PlanDecision,
    ProblemSpec,
    ReplanDecision,
    Solver,
    SolverConfig,
    WorkerAction,
    compile_plan_to_tasks,
    run_plan_step,
    run_replan_step,
    run_worker_tool_loop,
    validate_worker_scope,
)
from ares.ext.tools import (
    ListDirTool,
    PythonExecTool,
    ReadArtifactTool,
    ReadFileTool,
    SearchTextTool,
)
from ares.ext.viz import write_visualizer_html
from ares.store import ArtifactStore
from ares.types import DepOutcome, RunBudget

pytestmark = pytest.mark.live_llm


def _live_client(model_override: str | None = None) -> OpenAICompatClient:
    base_url = os.environ.get("ARES_LIVE_BASE_URL")
    if not base_url:
        pytest.skip("Set ARES_LIVE_BASE_URL (e.g. http://localhost:11434/v1) to run live LLM unit tests.")
    model = model_override or os.environ.get("ARES_LIVE_MODEL", "qwen3.8:latest")
    api_key = os.environ.get("ARES_LIVE_API_KEY", "ollama")
    return OpenAICompatClient(
        base_url=base_url,
        model=model,
        api_key=api_key,
        timeout_s=120.0,
        max_validation_retries=2,
    )


def test_live_plan_translates_to_valid_acyclic_ares_graph() -> None:
    """Verify the LLM emits a PlanDecision that compiles cleanly into an executable L1 DAG."""
    client = _live_client()
    spec = ProblemSpec(
        goal=(
            "Create a 3-task plan: (1) task 'scan_a' inspects log A, "
            "(2) task 'scan_b' inspects log B in parallel with scan_a, and "
            "(3) task 'merge' with kind='combine' depends_on=['scan_a', 'scan_b'] to combine findings."
        ),
        constraints=["Use exact task IDs scan_a, scan_b, and merge."],
    )
    decision, usage = run_plan_step(client, spec)
    assert isinstance(decision, PlanDecision)
    assert len(decision.tasks) >= 2
    assert usage.llm_calls >= 1

    compiled = compile_plan_to_tasks(decision)
    assert len(compiled) >= 2

    machine = StateMachine()

    @machine.state("root")
    def root_state(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Any:
        from ares import Spawn

        return Spawn(tasks=compiled)

    @machine.state("execute_task")
    def exec_state(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        return Done(output={"ok": task.id})

    @machine.state("ask_user")
    def ask_state(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        return Done(output="ok")

    res = machine.run(TaskSpec(id="root", state="root"))
    assert res.status == "done"


def test_live_worker_calls_file_and_artifact_tools_in_task_frame(tmp_path: Path) -> None:
    """Verify the LLM uses ListDir/SearchText/ReadFile/ReadArtifact inside an ARES task frame."""
    client = _live_client()
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "noise.txt").write_text("just filler lines\nnothing secret here\n", encoding="utf-8")
    (data_dir / "target_notes.txt").write_text(
        "header=ignore\nACCESS_CODE=ARES-7942\nfooter=done\n",
        encoding="utf-8",
    )

    store = ArtifactStore(tmp_path / "artifacts")
    art_ref = store.put_text("EXTRA_TAG=DELTA-99\n", name="hint.txt")
    spec = ProblemSpec(
        goal="Find the ACCESS_CODE in the data directory files and propose it as candidate.",
        data_sources=[DataSource(name="data", kind="dir", uri=str(data_dir))],
        context_artifacts=[art_ref],
    )
    tools = [
        ListDirTool([data_dir]),
        SearchTextTool([data_dir]),
        ReadFileTool([data_dir]),
        ReadArtifactTool(),
    ]

    action, trace, usage = run_worker_tool_loop(
        client,
        spec=spec,
        task_id="w_files",
        instructions=(
            f"Use list_dir or search_text/read_file on {data_dir} to locate ACCESS_CODE, "
            "then return action='propose' with candidate equal to the exact ACCESS_CODE string (e.g. ARES-7942)."
        ),
        tools=tools,
        store=store,
        run_dir=tmp_path,
        max_tool_steps=5,
    )
    assert isinstance(action, WorkerAction)
    assert usage.llm_calls >= 2
    assert len(trace) >= 1
    assert any(step["ok"] for step in trace)
    assert action.action == "propose"
    assert "ARES-7942" in str(action.candidate)


def test_live_worker_calls_python_tool_in_task_frame(tmp_path: Path) -> None:
    """Verify the LLM calls run_python inside a task frame and returns exact computed output."""
    client = _live_client()
    spec = ProblemSpec(goal="Compute exact arithmetic using run_python.")
    tools = [PythonExecTool(timeout_s=10.0)]

    action, trace, usage = run_worker_tool_loop(
        client,
        spec=spec,
        task_id="w_py",
        instructions=(
            "Call the run_python tool to compute sum(i * i for i in range(1, 26)) "
            "and then return action='propose' with candidate equal to the integer result."
        ),
        tools=tools,
        store=ArtifactStore(tmp_path / "artifacts"),
        run_dir=tmp_path,
        max_tool_steps=4,
    )
    assert isinstance(action, WorkerAction)
    assert any(step["tool"] == "run_python" and step["ok"] for step in trace)
    assert action.action == "propose"
    assert str(action.candidate).strip() == "5525" or action.candidate == 5525


def test_live_worker_emits_valid_local_graph_edit_or_note(tmp_path: Path) -> None:
    """Verify the LLM emits a schema-valid WorkerAction respecting local scope and note schema."""
    client = _live_client()
    notes = JsonlNoteIndex(tmp_path / "notes.jsonl")
    spec = ProblemSpec(goal="Publish a structured note or enqueue a prerequisite subtask.")

    action, _trace, usage = run_worker_tool_loop(
        client,
        spec=spec,
        task_id="w_local",
        instructions=(
            "You discovered you lack a prerequisite dataset parse. Do NOT propose a final solution yet. "
            "Instead emit action='enqueue_subtask' with a subtask {id, title, instructions} AND attach "
            "a NoteDraft in note={title, summary, tags}. Do NOT set prune_task_id."
        ),
        tools=[],
        note_index=notes,
        store=ArtifactStore(tmp_path / "artifacts"),
        run_dir=tmp_path,
        max_tool_steps=2,
    )
    assert isinstance(action, WorkerAction)
    assert usage.llm_calls >= 1
    scope_ok, scope_err = validate_worker_scope(
        action,
        worker_task_id="w_local",
        worker_depends_on=[],
    )
    assert scope_ok, f"Unexpected worker scope violation: {scope_err}"
    assert action.action in ("enqueue_subtask", "note_only", "propose")


def test_live_replan_combines_notes_after_failed_branch() -> None:
    """Verify Replanner synthesizes a combined candidate from NoteHits + failed/done GraphView."""
    client = _live_client()
    spec = ProblemSpec(
        goal="Combine PART_1 and PART_2 from the worker notes into '<PART_1>-<PART_2>' and propose it."
    )
    graph = GraphView(
        {
            "branch_dead": TaskSnapshot(
                id="branch_dead",
                state="execute_task",
                status="failed",
                error="Timed out",
            ),
            "branch_a": TaskSnapshot(
                id="branch_a",
                state="execute_task",
                status="done",
                has_output=True,
            ),
            "branch_b": TaskSnapshot(
                id="branch_b",
                state="execute_task",
                status="done",
                has_output=True,
            ),
        }
    )
    dep_outcomes = {
        "branch_dead": DepOutcome(task_id="branch_dead", status="failed", error="Timed out"),
        "branch_a": DepOutcome(task_id="branch_a", status="done", output="Published PART_1"),
        "branch_b": DepOutcome(task_id="branch_b", status="done", output="Published PART_2"),
    }
    note_hits = [
        NoteHit(
            note=Note(note_id="n1", title="First half", summary="PART_1 is SOLAR", tags=["part1"]),
            score=1.0,
        ),
        NoteHit(
            note=Note(note_id="n2", title="Second half", summary="PART_2 is FLARE", tags=["part2"]),
            score=1.0,
        ),
    ]

    decision, usage = run_replan_step(
        client,
        spec=spec,
        graph_view=graph,
        dep_outcomes=dep_outcomes,
        note_hits=note_hits,
    )
    assert isinstance(decision, ReplanDecision)
    assert usage.llm_calls >= 1
    assert decision.action == "propose"
    assert "SOLAR" in str(decision.candidate) and "FLARE" in str(decision.candidate)


def test_live_asymmetric_solver_e2e_with_command_verifier_and_viz(tmp_path: Path) -> None:
    """Asymmetric Solver smoke test: strong planner + tiny worker + CommandVerifier + HTML viz."""
    planner_model = os.environ.get("ARES_LIVE_PLANNER_MODEL") or os.environ.get(
        "ARES_LIVE_MODEL", "qwen3.8:latest"
    )
    worker_model = os.environ.get("ARES_LIVE_WORKER_MODEL") or os.environ.get(
        "ARES_LIVE_MODEL", "lfm3:latest"
    )
    planner_llm = _live_client(planner_model)
    worker_llm = _live_client(worker_model)

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "part_a.txt").write_text("LEFT=17\n", encoding="utf-8")
    (data_dir / "part_b.txt").write_text("RIGHT=23\n", encoding="utf-8")
    (data_dir / "noise.txt").write_text("ignore this line\n", encoding="utf-8")

    verifier_script = tmp_path / "verify_product.py"
    verifier_script.write_text(
        "import json, sys\n"
        "cand = json.load(sys.stdin)\n"
        "try:\n"
        "    val = int(str(cand).strip())\n"
        "except Exception:\n"
        "    val = None\n"
        "ok = (val == 491)\n"
        "print(json.dumps({'passed': ok, 'score': 1.0 if ok else 0.0, 'diagnostics': f'got={val}, expected=491'}))\n",
        encoding="utf-8",
    )

    spec = ProblemSpec(
        goal=(
            f"Inspect the files in {data_dir} to find integers LEFT and RIGHT, "
            "compute LEFT * RIGHT + 100 using run_python, and propose that single integer as candidate."
        ),
        constraints=["Propose only the integer result (no surrounding explanation in candidate)."],
        data_sources=[DataSource(name="data", kind="dir", uri=str(data_dir))],
    )
    verifier = CommandVerifier([sys.executable, str(verifier_script)], result_mode="json")
    tools = [
        ListDirTool([data_dir]),
        ReadFileTool([data_dir]),
        SearchTextTool([data_dir]),
        PythonExecTool(timeout_s=10.0),
        ReadArtifactTool(),
    ]

    run_dir = tmp_path / "asymmetric_run"
    solver = Solver(
        planner_llm=planner_llm,
        worker_llm=worker_llm,
        tools=tools,
        config=SolverConfig(budget=RunBudget(max_tasks=30), max_concurrent=2, max_replans=3),
    )
    res = solver.solve(spec, verifier, run_dir=run_dir)
    print(
        f"\n[Asymmetric Smoke] planner={planner_model} worker={worker_model} "
        f"status={res.status} solution={res.solution!r} wall_ms={res.wall_clock_ms} "
        f"usage_by_role={res.usage_by_role} stats={res.stats}"
    )

    assert res.status == "verified"
    assert int(str(res.solution).strip()) == 491
    assert set(res.usage_by_role.keys()) == {"planner", "worker"}
    assert res.usage_by_role["planner"].llm_calls >= 1
    assert res.usage_by_role["worker"].llm_calls >= 1

    for fname in ("result.json", "graph.json", "solver_events.jsonl", "state.json", "events.jsonl"):
        assert (run_dir / fname).exists(), f"Missing {fname}"

    viz_html = tmp_path / "trace.html"
    write_visualizer_html(viz_html, run_dir=run_dir, title=f"Asymmetric ({planner_model} + {worker_model})")
    assert viz_html.exists()
    assert planner_model in viz_html.read_text(encoding="utf-8")
