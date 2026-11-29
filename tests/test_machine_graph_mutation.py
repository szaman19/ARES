"""Milestone 2 tests for L1 mutable task graph primitives, pruning, and DepOutcome delivery."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest
from pydantic import TypeAdapter, ValidationError

from ares import (
    AddDep,
    AddTask,
    DepOutcome,
    Done,
    Event,
    Fail,
    GraphEdit,
    PruneBranch,
    RemoveDep,
    RunBudget,
    Spawn,
    StateMachine,
    Task,
    TaskContext,
    TaskSpec,
    UpdateTask,
)


def test_graph_edit_union_and_ctx_graph_immutability() -> None:
    adapter = TypeAdapter(GraphEdit)
    e1 = adapter.validate_python({"op": "add_task", "spec": {"state": "work"}})
    e2 = adapter.validate_python({"op": "update_task", "task_id": "t1", "input": {"k": 1}})
    e3 = adapter.validate_python({"op": "add_dep", "task_id": "t2", "dep_id": "t1"})
    e4 = adapter.validate_python({"op": "remove_dep", "task_id": "t2", "dep_id": "t1"})
    e5 = adapter.validate_python({"op": "prune_branch", "task_id": "t1", "reason": "stale"})
    assert isinstance(e1, AddTask)
    assert isinstance(e2, UpdateTask)
    assert isinstance(e3, AddDep)
    assert isinstance(e4, RemoveDep) and e4.prune_orphans is True
    assert isinstance(e5, PruneBranch)

    machine = StateMachine()
    observed: dict[str, Any] = {}

    @machine.state("root")
    def root(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Spawn:
        return Spawn(
            tasks=[
                TaskSpec(id="a", state="leaf", metadata={"tag": "alpha"}),
                TaskSpec(id="b", state="inspect", depends_on=["a"], metadata={"tag": "beta"}),
            ],
            then=TaskSpec(id="finish", state="collect"),
        )

    @machine.state("leaf")
    def leaf(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        return Done(output={"val": 7})

    @machine.state("inspect")
    def inspect_state(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        snap_a = ctx.graph.get("a")
        assert snap_a is not None
        assert snap_a.status == "done"
        assert snap_a.has_output is True
        with pytest.raises(ValidationError):
            snap_a.status = "failed"  # type: ignore[misc]
        snap_a.metadata["tag"] = "mutated"
        assert ctx.graph.get("a").metadata["tag"] == "alpha"  # type: ignore[union-attr]

        snap_self = ctx.graph.get(task.id)
        assert snap_self is not None and snap_self.status == "running"
        observed["deps"] = [s.id for s in ctx.graph.dependencies("b")]
        observed["dependents_of_a"] = [s.id for s in ctx.graph.dependents("a")]
        observed["done_leaves"] = [s.id for s in ctx.graph.tasks(status="done", state="leaf")]
        return Done(output=deps["a"]["val"] * 2)

    @machine.state("collect")
    def collect(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        return Done(output=deps["b"])

    res = machine.run(TaskSpec(id="root", state="root"))
    assert res.status == "done"
    assert res.output == 14
    assert observed["deps"] == ["a"]
    assert set(observed["dependents_of_a"]) == {"b", "finish"}
    assert observed["done_leaves"] == ["a"]
    assert res.tasks["a"].metadata["tag"] == "alpha"


def test_add_task_add_dep_and_update_task_injects_prerequisite() -> None:
    machine = StateMachine()
    events: list[Event] = []

    @machine.state("root")
    def root(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Spawn:
        return Spawn(
            tasks=[
                TaskSpec(id="discover", state="discover"),
                TaskSpec(
                    id="downstream",
                    state="downstream",
                    depends_on=["discover"],
                    input={"base": 10},
                ),
            ],
            then=TaskSpec(id="join", state="join"),
        )

    @machine.state("discover")
    def discover(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        return Done(
            output="discovered",
            graph_edits=[
                AddTask(spec=TaskSpec(id="prereq", state="prereq", input={"mult": 3})),
                AddDep(task_id="downstream", dep_id="prereq"),
                UpdateTask(
                    task_id="downstream",
                    input={"extra": 5},
                    metadata={"updated_by": "discover"},
                ),
            ],
        )

    @machine.state("prereq")
    def prereq(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        return Done(output=task.input["mult"] * 4)

    @machine.state("downstream")
    def downstream(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        return Done(output=task.input["base"] + task.input["extra"] + deps["prereq"])

    @machine.state("join")
    def join(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        return Done(output=deps["downstream"])

    res = machine.run(TaskSpec(id="root", state="root"), max_concurrent=1, on_event=events.append)
    assert res.status == "done"
    assert res.output == 27
    assert res.tasks["downstream"].metadata["updated_by"] == "discover"
    event_types = [e.event_type for e in events]
    assert "dep_added" in event_types
    assert "task_updated" in event_types


def test_update_task_rejects_done_and_running_targets() -> None:
    machine = StateMachine()

    @machine.state("root")
    def root(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Spawn:
        return Spawn(
            tasks=[
                TaskSpec(id="first", state="first"),
                TaskSpec(id="mutator", state="mutator", depends_on=["first"]),
            ],
            then=TaskSpec(id="join", state="join"),
        )

    @machine.state("first")
    def first(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        return Done(output="immutable", metadata={"orig": True})

    @machine.state("mutator")
    def mutator(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        return Done(
            output="ok",
            graph_edits=[UpdateTask(task_id="first", input={"hack": 1}, metadata={"orig": False})],
        )

    @machine.state("join")
    def join(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        return Done(output=deps)

    res = machine.run(TaskSpec(id="root", state="root"))
    assert res.status == "failed"
    assert res.tasks["first"].metadata["orig"] is True
    assert res.tasks["first"].input == {}
    assert "GraphEdit rejected" in (res.tasks["mutator"].error or "")


def test_single_consumer_remove_dep_prunes_orphan_subtree_and_unblocks() -> None:
    machine = StateMachine()
    events: list[Event] = []
    executed: list[str] = []

    @machine.state("root")
    def root(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Spawn:
        return Spawn(
            tasks=[
                TaskSpec(id="dead_leaf", state="dead_leaf"),
                TaskSpec(id="dead_mid", state="dead_mid", depends_on=["dead_leaf"]),
                TaskSpec(id="adapter", state="adapter"),
                TaskSpec(
                    id="consumer",
                    state="consumer",
                    depends_on=["dead_mid", "adapter"],
                ),
            ],
            then=TaskSpec(id="join", state="join"),
        )

    @machine.state("dead_leaf")
    def dead_leaf(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        executed.append(task.id)
        return Done(output="never")

    @machine.state("dead_mid")
    def dead_mid(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        executed.append(task.id)
        return Done(output="never")

    @machine.state("adapter")
    def adapter(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        executed.append(task.id)
        return Done(
            output="live_path",
            graph_edits=[
                RemoveDep(task_id="consumer", dep_id="dead_mid", prune_orphans=True),
                RemoveDep(task_id="join", dep_id="dead_mid", prune_orphans=True),
                RemoveDep(task_id="join", dep_id="dead_leaf", prune_orphans=True),
            ],
        )

    @machine.state("consumer")
    def consumer(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        executed.append(task.id)
        return Done(output=f"consumed:{deps['adapter']}")

    @machine.state("join")
    def join(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        return Done(output=deps["consumer"])

    res = machine.run(TaskSpec(id="root", state="root"), max_concurrent=2, on_event=events.append)
    assert res.status == "done"
    assert res.output == "consumed:live_path"
    assert res.tasks["dead_mid"].status == "cancelled"
    assert "dead_mid" not in executed
    event_types = [e.event_type for e in events]
    assert "dep_removed" in event_types
    assert "branch_pruned" in event_types


def test_diamond_dag_orphan_pruning_protects_shared_upstream_until_last_consumer_removed() -> None:
    machine = StateMachine()
    events: list[Event] = []

    @machine.state("root")
    def root(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Spawn:
        return Spawn(
            tasks=[
                TaskSpec(id="delay1", state="ok"),
                TaskSpec(id="delay2", state="ok", depends_on=["delay1"]),
                TaskSpec(id="delay3", state="ok", depends_on=["delay2"]),
                TaskSpec(id="upstream_u", state="ok", depends_on=["delay3"]),
                TaskSpec(id="shared_a", state="ok", depends_on=["upstream_u"]),
                TaskSpec(id="branch_b", state="ok", depends_on=["shared_a"]),
                TaskSpec(id="branch_c", state="ok", depends_on=["shared_a"]),
                TaskSpec(id="cut_b", state="cut_b"),
                TaskSpec(id="cut_c", state="cut_c", depends_on=["cut_b"]),
            ],
            then=TaskSpec(id="join", state="join", on_dep_failure="deliver"),
        )

    @machine.state("ok")
    def ok_state(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        return Done(output=task.id)

    b_removed_shared_still_pending = False

    @machine.state("cut_b")
    def cut_b(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        return Done(
            output="cut_b_done",
            graph_edits=[RemoveDep(task_id="branch_b", dep_id="shared_a", prune_orphans=True)],
        )

    @machine.state("cut_c")
    def cut_c(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        nonlocal b_removed_shared_still_pending
        snap_a = ctx.graph.get("shared_a")
        snap_u = ctx.graph.get("upstream_u")
        b_removed_shared_still_pending = (
            snap_a is not None
            and snap_a.status == "pending"
            and snap_u is not None
            and snap_u.status == "pending"
        )
        return Done(
            output="cut_c_done",
            graph_edits=[
                RemoveDep(task_id="join", dep_id="shared_a", prune_orphans=True),
                RemoveDep(task_id="join", dep_id="upstream_u", prune_orphans=True),
                RemoveDep(task_id="branch_c", dep_id="shared_a", prune_orphans=True),
            ],
        )

    @machine.state("join")
    def join(task: Task, deps: dict[str, DepOutcome], ctx: TaskContext) -> Done:
        return Done(output={k: v.status for k, v in deps.items()})

    res = machine.run(TaskSpec(id="root", state="root"), on_event=events.append)
    assert res.status == "done"
    assert b_removed_shared_still_pending is True
    assert res.tasks["shared_a"].status == "cancelled"
    assert res.tasks["upstream_u"].status == "cancelled"
    assert res.tasks["branch_b"].status == "done"
    assert res.tasks["branch_c"].status == "done"


def test_prune_branch_cancels_subtree_without_affecting_siblings() -> None:
    machine = StateMachine()
    events: list[Event] = []

    @machine.state("root")
    def root(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Spawn:
        return Spawn(
            tasks=[
                TaskSpec(id="slow_parent", state="slow_parent"),
                TaskSpec(id="fast_pruner", state="fast_pruner"),
                TaskSpec(id="good_sibling", state="good_sibling", depends_on=["fast_pruner"]),
            ],
            then=TaskSpec(id="collect", state="collect", on_dep_failure="deliver"),
        )

    @machine.state("slow_parent")
    def slow_parent(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Spawn:
        return Spawn(tasks=[TaskSpec(id="slow_child", state="slow_child")])

    @machine.state("slow_child")
    def slow_child(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        return Done(output="should_not_finish")

    @machine.state("fast_pruner")
    def fast_pruner(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        return Done(
            output="pruned_it",
            graph_edits=[PruneBranch(task_id="slow_parent", reason="dead_end")],
        )

    @machine.state("good_sibling")
    def good_sibling(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        return Done(output="sibling_ok")

    @machine.state("collect")
    def collect(task: Task, deps: dict[str, DepOutcome], ctx: TaskContext) -> Done:
        return Done(
            output={
                "slow": deps["slow_parent"].status,
                "good": deps["good_sibling"].output,
            }
        )

    res = machine.run(TaskSpec(id="root", state="root"), max_concurrent=2, on_event=events.append)
    assert res.status == "done"
    assert res.output == {"slow": "cancelled", "good": "sibling_ok"}
    assert res.tasks["slow_parent"].status == "cancelled"
    assert res.tasks["slow_child"].status == "cancelled"
    assert any(e.event_type == "branch_pruned" and e.task_id == "slow_parent" for e in events)


def test_atomic_rollback_on_cycle_and_same_wave_conflicting_edits() -> None:
    machine = StateMachine()
    events: list[Event] = []

    @machine.state("root")
    def root(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Spawn:
        return Spawn(
            tasks=[
                TaskSpec(id="bad_editor", state="bad_editor"),
                TaskSpec(id="gate", state="noop"),
                TaskSpec(id="p1", state="noop", depends_on=["gate"], input={"x": 1}),
                TaskSpec(id="p2", state="noop", depends_on=["p1"]),
            ],
            then=TaskSpec(id="join", state="join", on_dep_failure="deliver"),
        )

    @machine.state("bad_editor")
    def bad_editor(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        return Done(
            output="never",
            graph_edits=[
                AddTask(spec=TaskSpec(id="never_created", state="noop")),
                UpdateTask(task_id="p1", input={"x": 999}),
                AddDep(task_id="p1", dep_id="p2"),
            ],
        )

    @machine.state("noop")
    def noop(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        return Done(output=task.input)

    @machine.state("join")
    def join(task: Task, deps: dict[str, DepOutcome], ctx: TaskContext) -> Done:
        return Done(output={k: v.status for k, v in deps.items()})

    res = machine.run(TaskSpec(id="root", state="root"), on_event=events.append)
    assert res.status == "done"
    assert "never_created" not in res.tasks
    assert res.tasks["p1"].input == {"x": 1}
    assert res.tasks["bad_editor"].status == "failed"
    assert "Cycle detected" in (res.tasks["bad_editor"].error or "")
    assert not any(e.event_type in ("task_updated", "dep_added") for e in events)

    machine_conc = StateMachine()

    @machine_conc.state("root")
    def root_c(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Spawn:
        return Spawn(
            tasks=[
                TaskSpec(id="e1", state="e1"),
                TaskSpec(id="e2", state="e2"),
                TaskSpec(id="d1", state="noop", depends_on=["e1", "e2"]),
                TaskSpec(id="d2", state="noop", depends_on=["e1", "e2"]),
            ],
            then=TaskSpec(id="join", state="join", on_dep_failure="deliver"),
        )

    @machine_conc.state("e1")
    def e1(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        return Done(output="e1", graph_edits=[AddDep(task_id="d1", dep_id="d2")])

    @machine_conc.state("e2")
    def e2(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        return Done(output="e2", graph_edits=[AddDep(task_id="d2", dep_id="d1")])

    @machine_conc.state("noop")
    def noop_c(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        return Done(output="ok")

    @machine_conc.state("join")
    def join_c(task: Task, deps: dict[str, DepOutcome], ctx: TaskContext) -> Done:
        return Done(output={k: v.status for k, v in deps.items()})

    res_conc = machine_conc.run(TaskSpec(id="root", state="root"), max_concurrent=4)
    assert res_conc.status == "done"
    assert res_conc.tasks["e1"].status == "done"
    assert res_conc.tasks["e2"].status == "failed"
    assert res_conc.tasks["d1"].status == "failed"
    assert res_conc.tasks["d2"].status == "failed"


def test_on_dep_failure_deliver_receives_done_failed_cancelled_and_recovers() -> None:
    machine = StateMachine()

    @machine.state("root")
    def root(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Spawn:
        return Spawn(
            tasks=[
                TaskSpec(id="t_done", state="do_ok"),
                TaskSpec(id="t_fail", state="do_fail"),
                TaskSpec(id="t_cancel", state="do_ok", depends_on=["t_done"]),
                TaskSpec(id="pruner", state="do_prune"),
            ],
            then=TaskSpec(id="replanner", state="replan", on_dep_failure="deliver"),
        )

    @machine.state("do_ok")
    def do_ok(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        return Done(output="good_value")

    @machine.state("do_fail")
    def do_fail(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Fail:
        return Fail(error="boom")

    @machine.state("do_prune")
    def do_prune(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        return Done(output="pruner_done", graph_edits=[PruneBranch(task_id="t_cancel")])

    @machine.state("replan")
    def replan(task: Task, deps: dict[str, DepOutcome], ctx: TaskContext) -> Spawn | Done:
        assert isinstance(deps["t_done"], DepOutcome)
        assert deps["t_done"].status == "done"
        assert deps["t_done"].output == "good_value"
        assert deps["t_fail"].status == "failed"
        assert deps["t_fail"].error == "boom"
        assert deps["t_cancel"].status == "cancelled"
        return Spawn(
            tasks=[TaskSpec(id="recovery", state="recover", input={"seed": deps["t_done"].output})],
            then=TaskSpec(id="final", state="finish"),
        )

    @machine.state("recover")
    def recover(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        return Done(output=f"recovered:{task.input['seed']}")

    @machine.state("finish")
    def finish(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        return Done(output=deps["recovery"])

    res = machine.run(TaskSpec(id="root", state="root"), max_concurrent=1)
    assert res.status == "done"
    assert res.output == "recovered:good_value"


def test_crash_and_resume_after_graph_mutation_preserves_prunes_and_skips_done(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "mutated_crash_run"
    counts: dict[str, int] = {}
    lock = threading.Lock()

    def build_machine() -> StateMachine:
        m = StateMachine()

        @m.state("root")
        def root(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Spawn:
            return Spawn(
                tasks=[
                    TaskSpec(id="mutator", state="mutator"),
                    TaskSpec(id="gate", state="gate"),
                    TaskSpec(id="dead", state="dead", depends_on=["gate"]),
                    TaskSpec(id="target", state="target", depends_on=["dead"], input={"v": 1}),
                ],
                then=TaskSpec(id="join", state="join", on_dep_failure="deliver"),
            )

        @m.state("gate")
        def gate(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
            return Done(output="gate")

        @m.state("mutator")
        def mutator(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
            with lock:
                counts[task.id] = counts.get(task.id, 0) + 1
            return Done(
                output="mutated",
                graph_edits=[
                    AddTask(spec=TaskSpec(id="injected", state="injected")),
                    AddDep(task_id="target", dep_id="injected"),
                    UpdateTask(task_id="target", input={"v": 10}),
                    RemoveDep(task_id="join", dep_id="dead", prune_orphans=True),
                    RemoveDep(task_id="target", dep_id="dead", prune_orphans=True),
                ],
            )

        @m.state("dead")
        def dead(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
            with lock:
                counts[task.id] = counts.get(task.id, 0) + 1
            return Done(output="dead")

        @m.state("injected")
        def injected(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
            with lock:
                counts[task.id] = counts.get(task.id, 0) + 1
            return Done(output=5)

        @m.state("target")
        def target(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
            with lock:
                counts[task.id] = counts.get(task.id, 0) + 1
            return Done(output=task.input["v"] + deps["injected"])

        @m.state("join")
        def join(task: Task, deps: dict[str, DepOutcome], ctx: TaskContext) -> Done:
            return Done(output=deps["target"].output)

        return m

    m1 = build_machine()
    res1 = m1.run(TaskSpec(id="root", state="root"), run_dir=run_dir, max_concurrent=1)
    assert res1.status == "done"
    assert res1.output == 15
    assert res1.tasks["dead"].status == "cancelled"
    assert counts["mutator"] == 1
    assert counts["injected"] == 1
    assert counts["target"] == 1
    assert counts.get("dead", 0) == 0

    state_path = run_dir / "state.json"
    snapshot = json.loads(state_path.read_text(encoding="utf-8"))
    snapshot["tasks"]["target"]["status"] = "running"
    snapshot["tasks"]["target"]["output"] = None
    snapshot["tasks"]["join"]["status"] = "pending"
    snapshot["tasks"]["join"]["output"] = None
    snapshot["tasks"]["root"]["status"] = "waiting"
    snapshot["tasks"]["root"]["output"] = None
    state_path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")

    m2 = build_machine()
    res2 = m2.resume(run_dir, max_concurrent=1)
    assert res2.status == "done"
    assert res2.output == 15
    assert counts["mutator"] == 1
    assert counts["injected"] == 1
    assert counts.get("dead", 0) == 0
    assert counts["target"] == 2
    assert res2.tasks["dead"].status == "cancelled"


def test_add_task_enforces_max_tasks_and_max_depth_budgets() -> None:
    machine = StateMachine()

    @machine.state("root")
    def root(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        return Done(
            output="done",
            graph_edits=[AddTask(spec=TaskSpec(id="extra", state="leaf"))],
        )

    @machine.state("leaf")
    def leaf(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        return Done(output="leaf")

    res_tasks = machine.run(
        TaskSpec(id="root", state="root"),
        budget=RunBudget(max_tasks=1),
    )
    assert res_tasks.status == "budget_exceeded"
    assert "extra" not in res_tasks.tasks

    res_depth = machine.run(
        TaskSpec(id="root", state="root"),
        budget=RunBudget(max_depth=0),
    )
    assert res_depth.status == "budget_exceeded"
    assert "extra" not in res_depth.tasks
