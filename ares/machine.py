"""Pushdown Automaton (PDA) + Dependency DAG execution engine."""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Callable, Literal, TypeVar

from ares.store import ArtifactStore, CheckpointStore, ProcStore, TaskProcHandle
from ares.types import (
    AddDep,
    AddTask,
    DepOutcome,
    Done,
    Event,
    EventType,
    Fail,
    GraphEdit,
    GraphView,
    JoinMode,
    PruneBranch,
    RemoveDep,
    RunBudget,
    RunResult,
    Spawn,
    Suspend,
    Task,
    TaskSnapshot,
    TaskSpec,
    Transition,
    UpdateTask,
    Usage,
)

F = TypeVar("F", bound=Callable[..., Transition])


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _compute_dedup_key(task: Task, tasks: dict[str, Task]) -> str:
    if task.on_dep_failure == "deliver":
        deps_payload: dict[str, Any] = {
            dep_id: {
                "status": tasks[dep_id].status,
                "output": tasks[dep_id].output if tasks[dep_id].status == "done" else None,
                "error": tasks[dep_id].error,
            }
            for dep_id in sorted(task.depends_on)
        }
    else:
        deps_payload = {dep_id: tasks[dep_id].output for dep_id in sorted(task.depends_on)}
    payload = {
        "state": task.state,
        "input": task.input,
        "deps": deps_payload,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return f"auto:{hashlib.sha256(raw).hexdigest()}"


class _GraphEditError(Exception):
    """Internal validation error triggering atomic rollback of a GraphEdit batch."""


class _GraphEditBudgetError(Exception):
    """Internal budget exhaustion error during GraphEdit application."""


class TaskContext:
    """Execution context passed to each state handler invocation."""

    def __init__(
        self,
        *,
        store: ArtifactStore,
        resume_data: Any = None,
        task_id: str | None = None,
        run_id: str | None = None,
        emit_fn: Callable[[EventType, str | None, dict[str, Any] | None], Event] | None = None,
        graph: GraphView | None = None,
        proc: TaskProcHandle | None = None,
    ) -> None:
        self.store = store
        self.resume_data = resume_data
        self.task_id = task_id
        self.run_id = run_id
        self._emit_fn = emit_fn
        self._graph = graph if graph is not None else GraphView()
        self._proc = proc if proc is not None else ProcStore(None).handle(task_id or "detached")
        self._usage = Usage()
        self._usage_lock = Lock()

    @property
    def proc(self) -> TaskProcHandle:
        """Task-scoped process frame handle backed by core ProcStore."""
        return self._proc

    @property
    def graph(self) -> GraphView:
        """Read-only snapshot of the live task graph at the start of this wave."""
        return self._graph

    def record_usage(
        self,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int | None = None,
        llm_calls: int = 1,
        cost_usd: float = 0.0,
    ) -> Usage:
        """Record LLM token, call, and cost usage for the current task."""
        resolved_total = (
            total_tokens if total_tokens is not None else (prompt_tokens + completion_tokens)
        )
        delta = Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=resolved_total,
            llm_calls=llm_calls,
            cost_usd=cost_usd,
        )
        with self._usage_lock:
            self._usage = self._usage.add(delta)
            return self._usage

    def recorded_usage(self) -> Usage:
        """Return cumulative Usage recorded on this TaskContext."""
        with self._usage_lock:
            return self._usage.model_copy()

    def emit(
        self,
        event_type: EventType,
        payload: dict[str, Any] | None = None,
    ) -> Event:
        """Emit a structured lifecycle event scoped to the current task."""
        if self._emit_fn is None:
            return Event(
                seq=0,
                timestamp=_utc_now_iso(),
                event_type=event_type,
                task_id=self.task_id,
                payload=payload or {},
            )
        return self._emit_fn(event_type, self.task_id, payload)


@dataclass(slots=True)
class StateConfig:
    """Registered handler configuration for a named machine state."""

    name: str
    fn: Callable[[Task, dict[str, Any], TaskContext], Transition]
    deterministic: bool = False
    max_retries: int = 0
    deduplicate: bool = False


class _RunSession:
    """Mutable per-run coordinator owned by the main scheduler loop."""

    def __init__(
        self,
        *,
        machine: StateMachine,
        run_id: str,
        root_task_id: str,
        tasks: dict[str, Task],
        store: ArtifactStore,
        checkpoint: CheckpointStore | None,
        proc_store: ProcStore | None = None,
        budget: RunBudget,
        max_concurrent: int,
        on_event: Callable[[Event], None] | None,
        task_seq: int = 0,
        event_seq: int = 0,
        run_dir: str | None = None,
    ) -> None:
        self.machine = machine
        self.run_id = run_id
        self.root_task_id = root_task_id
        self.tasks = tasks
        self.store = store
        self.checkpoint = checkpoint
        self.proc_store = proc_store if proc_store is not None else ProcStore(None)
        self.budget = budget
        self.max_concurrent = max(1, max_concurrent)
        self.on_event = on_event
        self.task_seq = task_seq
        self.event_seq = event_seq
        self.run_dir = run_dir
        self._event_lock = Lock()
        self._start_monotonic = time.monotonic()
        self.budget_exceeded = False

    def emit(
        self,
        event_type: EventType,
        task_id: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> Event:
        with self._event_lock:
            self.event_seq += 1
            event = Event(
                seq=self.event_seq,
                timestamp=_utc_now_iso(),
                event_type=event_type,
                task_id=task_id,
                payload=dict(payload) if payload else {},
            )
            if self.checkpoint is not None:
                self.checkpoint.append_event(event)
            if self.on_event is not None:
                self.on_event(event)
            return event

    def save_checkpoint(self) -> None:
        if self.checkpoint is None:
            return
        self.emit("checkpoint_saved", payload={"task_count": len(self.tasks)})
        snapshot = {
            "version": 2,
            "run_id": self.run_id,
            "root_task_id": self.root_task_id,
            "task_seq": self.task_seq,
            "event_seq": self.event_seq,
            "budget": self.budget.model_dump(),
            "tasks": {tid: task.model_dump() for tid, task in self.tasks.items()},
        }
        self.checkpoint.save_state(snapshot)

    def _next_task_id(self) -> str:
        while True:
            self.task_seq += 1
            candidate = f"task_{self.task_seq}"
            if candidate not in self.tasks:
                return candidate

    def _ancestor_ids(self, task_id: str | None) -> set[str]:
        ancestors: set[str] = set()
        cur = task_id
        while cur is not None:
            ancestors.add(cur)
            parent = self.tasks.get(cur)
            cur = parent.parent_id if parent is not None else None
        return ancestors

    def _validate_no_cycles(self, candidate_tasks: dict[str, Task]) -> None:
        terminal = ("done", "failed", "cancelled")
        state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=visited

        def dfs(node_id: str) -> None:
            mark = state.get(node_id, 0)
            if mark == 1:
                raise ValueError(f"Cycle detected in task dependencies involving {node_id!r}")
            if mark == 2:
                return
            node = candidate_tasks[node_id]
            if node.status in terminal:
                state[node_id] = 2
                return
            state[node_id] = 1
            for dep_id in node.depends_on:
                dfs(dep_id)
            if node.continuation_id is not None:
                dfs(node.continuation_id)
            for child_id in node.wait_for:
                dfs(child_id)
            state[node_id] = 2

        for tid, task in candidate_tasks.items():
            if task.status not in terminal and state.get(tid, 0) == 0:
                dfs(tid)

    def _record_proc_meta(self, task: Task, *, event: str) -> None:
        self.proc_store.record_meta(
            task.id,
            state=task.state,
            status=task.status,
            parent_id=task.parent_id,
            depth=task.depth,
            depends_on=task.depends_on,
            attempt=task.attempts,
            input_preview=task.input,
            metadata=task.metadata,
            event=event,
        )

    def _record_proc_outcome(self, task: Task, *, error: str | None = None) -> None:
        self.proc_store.record_outcome(
            task.id,
            status=task.status,
            attempt=task.attempts,
            error=error if error is not None else task.error,
            output_preview=task.output,
        )

    def enqueue_batch(
        self,
        specs: list[TaskSpec],
        *,
        parent_id: str | None,
        depth: int,
        then_depth: int | None = None,
        then_spec: TaskSpec | None = None,
        join_mode: JoinMode = "all",
    ) -> tuple[list[Task], Task | None]:
        """Materialize specs + optional ``then`` continuation and validate DAG invariants."""
        eff_then_depth = depth if then_depth is None else then_depth
        assigned_ids: list[str] = []
        batch_ids: set[str] = set()

        def allocate_id(spec: TaskSpec) -> str:
            if spec.id is not None:
                if spec.id in self.tasks or spec.id in batch_ids:
                    raise ValueError(f"Duplicate task id: {spec.id!r}")
                batch_ids.add(spec.id)
                return spec.id
            while True:
                candidate = self._next_task_id()
                if candidate not in batch_ids:
                    batch_ids.add(candidate)
                    return candidate

        for spec in specs:
            assigned_ids.append(allocate_id(spec))

        then_id: str | None = None
        if then_spec is not None:
            then_id = allocate_id(then_spec)

        new_tasks: dict[str, Task] = {}
        ancestors = self._ancestor_ids(parent_id)

        for spec, tid in zip(specs, assigned_ids, strict=True):
            deps = list(dict.fromkeys(spec.depends_on))
            cfg = self.machine._states.get(spec.state)
            new_tasks[tid] = Task(
                id=tid,
                state=spec.state,
                input=dict(spec.input),
                depends_on=deps,
                parent_id=parent_id,
                depth=depth,
                dedup_key=spec.dedup_key,
                on_dep_failure=spec.on_dep_failure,
                deterministic=bool(cfg.deterministic) if cfg is not None else False,
                metadata=dict(spec.metadata),
            )

        then_task: Task | None = None
        if then_spec is not None and then_id is not None:
            if join_mode == "any":
                then_deps = list(dict.fromkeys(then_spec.depends_on))
                then_status: Any = "waiting"
            else:
                then_deps = list(dict.fromkeys([*then_spec.depends_on, *assigned_ids]))
                then_status = "pending"
            then_cfg = self.machine._states.get(then_spec.state)
            then_task = Task(
                id=then_id,
                state=then_spec.state,
                input=dict(then_spec.input),
                depends_on=then_deps,
                parent_id=parent_id,
                depth=eff_then_depth,
                status=then_status,
                dedup_key=then_spec.dedup_key,
                on_dep_failure=then_spec.on_dep_failure,
                deterministic=bool(then_cfg.deterministic) if then_cfg is not None else False,
                metadata=dict(then_spec.metadata),
            )
            new_tasks[then_id] = then_task

        combined = {**self.tasks, **new_tasks}
        for tid, task in new_tasks.items():
            for dep_id in task.depends_on:
                if dep_id == tid:
                    raise ValueError(f"Task {tid!r} cannot depend on itself")
                if dep_id not in combined:
                    raise ValueError(f"Task {tid!r} depends on unknown task {dep_id!r}")
                if dep_id in ancestors and combined[dep_id].status != "done":
                    raise ValueError(
                        f"Task {tid!r} depends on active ancestor {dep_id!r}, creating a cycle"
                    )

        self._validate_no_cycles(combined)

        self.tasks.update(new_tasks)
        children = [new_tasks[cid] for cid in assigned_ids]
        for task in children:
            self._record_proc_meta(task, event="enqueued")
            self.emit(
                "task_enqueued",
                task_id=task.id,
                payload={"state": task.state, "depth": task.depth, "parent_id": parent_id},
            )
        if then_task is not None:
            self._record_proc_meta(then_task, event="enqueued")
            self.emit(
                "task_enqueued",
                task_id=then_task.id,
                payload={
                    "state": then_task.state,
                    "depth": then_task.depth,
                    "parent_id": parent_id,
                    "is_continuation": True,
                },
            )
        return children, then_task

    def _has_cancelled_ancestor(self, task: Task) -> bool:
        cur = task.parent_id
        while cur is not None:
            parent = self.tasks.get(cur)
            if parent is None:
                return False
            if parent.status == "cancelled":
                return True
            cur = parent.parent_id
        return False

    def _cancel_subtree(self, root_id: str, *, reason: str) -> None:
        if root_id not in self.tasks:
            return
        children_by_parent: dict[str, list[str]] = {}
        for tid, t in self.tasks.items():
            if t.parent_id is not None:
                children_by_parent.setdefault(t.parent_id, []).append(tid)

        queue: list[str] = [root_id]
        visited: set[str] = set()
        while queue:
            tid = queue.pop(0)
            if tid in visited:
                continue
            visited.add(tid)
            t = self.tasks.get(tid)
            if t is None:
                continue
            for child_id in children_by_parent.get(tid, ()):
                if child_id not in visited:
                    queue.append(child_id)
            if t.continuation_id is not None and t.continuation_id not in visited:
                queue.append(t.continuation_id)
            for wf_id in t.wait_for:
                if wf_id not in visited:
                    queue.append(wf_id)

            if t.status in ("pending", "waiting", "suspended", "running"):
                t.status = "cancelled"
                t.suspend_reason = None
                self._record_proc_meta(t, event="cancelled")
                self._record_proc_outcome(t, error=reason)
                self.proc_store.append_log(
                    t.id,
                    "task_cancelled",
                    {"reason": reason},
                    attempt=t.attempts,
                )
                self.emit(
                    "task_cancelled",
                    task_id=t.id,
                    payload={"reason": reason},
                )

    def propagate_pops(self) -> None:
        """Run fixed-point PDA pop propagation, dependency failure, and race resolution."""
        changed = True
        while changed:
            changed = False

            # 1. Propagate dependency failures/cancellations to pending tasks (unless on_dep_failure == "deliver").
            for task in list(self.tasks.values()):
                if task.status != "pending":
                    continue
                if task.on_dep_failure == "deliver":
                    continue
                failed_dep = next(
                    (
                        self.tasks[dep_id]
                        for dep_id in task.depends_on
                        if self.tasks[dep_id].status in ("failed", "cancelled")
                    ),
                    None,
                )
                if failed_dep is not None:
                    task.status = "failed"
                    task.error = (
                        f"Dependency {failed_dep.id} {failed_dep.status}: {failed_dep.error or ''}"
                    ).strip()
                    self._record_proc_meta(task, event="failed")
                    self._record_proc_outcome(task)
                    self.proc_store.append_log(
                        task.id,
                        "task_failed",
                        {"failed_dependency": failed_dep.id, "error": task.error},
                        attempt=task.attempts,
                    )
                    self.emit(
                        "task_failed",
                        task_id=task.id,
                        payload={"failed_dependency": failed_dep.id, "error": task.error},
                    )
                    changed = True

            # 2. Resolve waiting PDA parents (race join="any" first, then join="all").
            for task in list(self.tasks.values()):
                if task.status != "waiting":
                    continue

                if task.join_mode == "any" and task.wait_for:
                    children = [self.tasks[cid] for cid in task.wait_for]
                    winner = next((c for c in children if c.status == "done"), None)
                    if winner is not None:
                        for other in children:
                            if other.id != winner.id:
                                self._cancel_subtree(other.id, reason=f"race_won_by:{winner.id}")
                        if task.continuation_id is not None:
                            cont = self.tasks[task.continuation_id]
                            if winner.id not in cont.depends_on:
                                cont.depends_on.append(winner.id)
                            if cont.status == "waiting":
                                cont.status = "pending"
                            task.wait_for = []
                            task.join_mode = "all"
                        else:
                            task.output = winner.output
                            task.spilled_artifact_id = winner.spilled_artifact_id
                            task.wait_for = []
                            task.status = "done"
                            self._record_proc_meta(task, event="done")
                            self._record_proc_outcome(task)
                            self.emit(
                                "task_done",
                                task_id=task.id,
                                payload={"race_winner": winner.id},
                            )
                        changed = True
                        continue

                    if all(c.status in ("failed", "cancelled") for c in children):
                        first_fail = next((c for c in children if c.status == "failed"), children[0])
                        err = first_fail.error or "All race children failed"
                        if task.continuation_id is not None:
                            self._cancel_subtree(
                                task.continuation_id,
                                reason="all_race_children_failed",
                            )
                        task.status = "failed"
                        task.error = err
                        task.wait_for = []
                        self._record_proc_meta(task, event="failed")
                        self._record_proc_outcome(task)
                        self.emit(
                            "task_failed",
                            task_id=task.id,
                            payload={"failed_child": first_fail.id, "error": err},
                        )
                        changed = True
                        continue

                    # Race still active; wait for a winner or all-failed.
                    continue

                if task.continuation_id is not None:
                    cont = self.tasks[task.continuation_id]
                    if cont.status == "done":
                        task.output = cont.output
                        task.spilled_artifact_id = cont.spilled_artifact_id
                        task.status = "done"
                        self._record_proc_meta(task, event="done")
                        self._record_proc_outcome(task)
                        self.emit(
                            "task_done",
                            task_id=task.id,
                            payload={"popped_from": cont.id},
                        )
                        changed = True
                    elif cont.status == "failed":
                        task.status = "failed"
                        task.error = cont.error
                        self._record_proc_meta(task, event="failed")
                        self._record_proc_outcome(task)
                        self.emit(
                            "task_failed",
                            task_id=task.id,
                            payload={"failed_child": cont.id, "error": cont.error},
                        )
                        changed = True
                    elif cont.status == "cancelled":
                        task.status = "cancelled"
                        self._record_proc_meta(task, event="cancelled")
                        self._record_proc_outcome(task, error=f"continuation_cancelled:{cont.id}")
                        self.emit(
                            "task_cancelled",
                            task_id=task.id,
                            payload={"reason": f"continuation_cancelled:{cont.id}"},
                        )
                        changed = True
                elif task.wait_for:
                    children = [self.tasks[cid] for cid in task.wait_for]
                    if task.on_dep_failure == "deliver":
                        if all(c.status in ("done", "failed", "cancelled") for c in children):
                            outcomes = {
                                c.id: DepOutcome(
                                    task_id=c.id,
                                    status=c.status,
                                    output=c.output if c.status == "done" else None,
                                    error=c.error,
                                )
                                for c in children
                            }
                            output_val, ref = self.store.maybe_spill(
                                {cid: o.model_dump() for cid, o in outcomes.items()},
                                self.budget.max_inline_bytes,
                            )
                            task.output = output_val if ref is not None else outcomes
                            if ref is not None:
                                task.spilled_artifact_id = ref.ref_id
                            task.status = "done"
                            self._record_proc_meta(task, event="done")
                            self._record_proc_outcome(task)
                            self.emit(
                                "task_done",
                                task_id=task.id,
                                payload={"gathered": list(task.wait_for), "on_dep_failure": "deliver"},
                            )
                            changed = True
                    else:
                        bad_children = [c for c in children if c.status in ("failed", "cancelled")]
                        if bad_children:
                            first_bad = bad_children[0]
                            task.status = "failed"
                            task.error = (
                                first_bad.error
                                or f"Child task {first_bad.id} {'failed' if first_bad.status == 'failed' else 'cancelled'}"
                            )
                            self._record_proc_meta(task, event="failed")
                            self._record_proc_outcome(task)
                            self.emit(
                                "task_failed",
                                task_id=task.id,
                                payload={"failed_child": first_bad.id, "error": task.error},
                            )
                            changed = True
                        elif all(c.status == "done" for c in children):
                            gathered = {c.id: c.output for c in children}
                            output_val, ref = self.store.maybe_spill(
                                gathered,
                                self.budget.max_inline_bytes,
                            )
                            task.output = output_val
                            if ref is not None:
                                task.spilled_artifact_id = ref.ref_id
                            task.status = "done"
                            self._record_proc_meta(task, event="done")
                            self._record_proc_outcome(task)
                            self.emit(
                                "task_done",
                                task_id=task.id,
                                payload={"gathered": list(task.wait_for)},
                            )
                            changed = True

    def _done_by_dedup_key(self) -> dict[str, Task]:
        mapping: dict[str, Task] = {}
        for task in self.tasks.values():
            if task.status == "done" and task.dedup_key is not None and task.dedup_key not in mapping:
                mapping[task.dedup_key] = task
        return mapping

    def _select_ready_wave(self) -> list[Task]:
        """Resolve immediate deduplications and return the next concurrent wave."""
        while True:
            done_dedup = self._done_by_dedup_key()
            wave_keys: set[str] = set()
            wave: list[Task] = []
            resolved_any = False

            for task in self.tasks.values():
                if task.status != "pending":
                    continue
                if task.on_dep_failure == "deliver":
                    ready = all(
                        self.tasks[dep_id].status in ("done", "failed", "cancelled")
                        for dep_id in task.depends_on
                    )
                else:
                    ready = all(self.tasks[dep_id].status == "done" for dep_id in task.depends_on)
                if not ready:
                    continue

                cfg = self.machine._states.get(task.state)
                if task.dedup_key is None and cfg is not None and cfg.deduplicate:
                    task.dedup_key = _compute_dedup_key(task, self.tasks)

                key = task.dedup_key
                if key is not None:
                    if key in done_dedup:
                        source = done_dedup[key]
                        task.output = source.output
                        task.spilled_artifact_id = source.spilled_artifact_id
                        task.status = "done"
                        self._record_proc_meta(task, event="deduped")
                        self._record_proc_outcome(task)
                        self.proc_store.append_log(
                            task.id,
                            "task_deduped",
                            {"dedup_key": key, "source_task_id": source.id},
                            attempt=task.attempts,
                        )
                        self.emit(
                            "task_deduped",
                            task_id=task.id,
                            payload={"dedup_key": key, "source_task_id": source.id},
                        )
                        resolved_any = True
                        continue
                    if key in wave_keys:
                        # Defer duplicate in the same wave so it deduplicates next tick.
                        continue
                    wave_keys.add(key)

                wave.append(task)

            if resolved_any:
                self.propagate_pops()
                continue
            return wave

    def _build_graph_view(self) -> GraphView:
        snapshots = {
            tid: TaskSnapshot(
                id=t.id,
                state=t.state,
                status=t.status,
                parent_id=t.parent_id,
                depth=t.depth,
                depends_on=tuple(t.depends_on),
                error=t.error,
                metadata=deepcopy(t.metadata),
                has_output=(t.output is not None or t.spilled_artifact_id is not None),
            )
            for tid, t in self.tasks.items()
        }
        return GraphView(snapshots)

    def _execute_task(
        self, task_snapshot: Task, deps: dict[str, Any], graph: GraphView
    ) -> tuple[Transition, float, Usage]:
        start = time.perf_counter()
        cfg = self.machine._states.get(task_snapshot.state)
        if cfg is None:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return (
                Fail(error=f"Unknown state: {task_snapshot.state!r}", retryable=False),
                elapsed_ms,
                Usage(),
            )

        ctx = TaskContext(
            store=self.store,
            resume_data=task_snapshot.resume_data,
            task_id=task_snapshot.id,
            run_id=self.run_id,
            emit_fn=self.emit,
            graph=graph,
            proc=self.proc_store.handle(task_snapshot.id, attempt=task_snapshot.attempts),
        )
        try:
            result = cfg.fn(task_snapshot, deps, ctx)
            if not isinstance(result, (Done, Spawn, Suspend, Fail)):
                transition: Transition = Fail(
                    error=f"State {task_snapshot.state!r} returned invalid transition {type(result).__name__}",
                    retryable=False,
                )
            else:
                transition = result
        except Exception as exc:
            message = str(exc) or type(exc).__name__
            transition = Fail(error=message, retryable=False)

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return transition, elapsed_ms, ctx.recorded_usage()

    @staticmethod
    def _has_active_consumer(candidate_tasks: dict[str, Task], target_id: str) -> bool:
        for task in candidate_tasks.values():
            if task.id == target_id:
                continue
            if task.status not in ("pending", "running", "waiting", "suspended"):
                continue
            if (
                target_id in task.depends_on
                or target_id in task.wait_for
                or task.continuation_id == target_id
            ):
                return True
        return False

    def _prune_orphans_in_candidate(
        self,
        candidate_tasks: dict[str, Task],
        initial_ids: list[str],
        *,
        removed_from: str,
        staged_events: list[tuple[EventType, str | None, dict[str, Any]]],
    ) -> None:
        children_by_parent: dict[str, list[str]] = {}
        for tid, t in candidate_tasks.items():
            if t.parent_id is not None:
                children_by_parent.setdefault(t.parent_id, []).append(tid)

        queue: list[str] = list(initial_ids)
        while queue:
            cand_id = queue.pop(0)
            if cand_id == self.root_task_id:
                continue
            cand = candidate_tasks.get(cand_id)
            if cand is None or cand.status not in ("pending", "running", "waiting", "suspended"):
                continue
            if self._has_active_consumer(candidate_tasks, cand_id):
                continue

            cand.status = "cancelled"
            cand.suspend_reason = None
            staged_events.append(
                (
                    "task_cancelled",
                    cand.id,
                    {"reason": f"orphan_pruned_from:{removed_from}"},
                )
            )
            staged_events.append(
                (
                    "branch_pruned",
                    cand.id,
                    {"reason": "orphan_pruned", "removed_from": removed_from},
                )
            )

            for dep_id in cand.depends_on:
                queue.append(dep_id)
            for wf_id in cand.wait_for:
                queue.append(wf_id)
            if cand.continuation_id is not None:
                queue.append(cand.continuation_id)
            for child_id in children_by_parent.get(cand.id, ()):
                queue.append(child_id)

    def _prune_branch_in_candidate(
        self,
        candidate_tasks: dict[str, Task],
        root_id: str,
        *,
        reason: str,
        staged_events: list[tuple[EventType, str | None, dict[str, Any]]],
    ) -> None:
        if root_id not in candidate_tasks:
            raise _GraphEditError(f"PruneBranch target {root_id!r} does not exist")
        if root_id == self.root_task_id:
            raise _GraphEditError("Cannot prune root task")

        children_by_parent: dict[str, list[str]] = {}
        for tid, t in candidate_tasks.items():
            if t.parent_id is not None:
                children_by_parent.setdefault(t.parent_id, []).append(tid)

        queue: list[str] = [root_id]
        visited: set[str] = set()
        cancelled_ids: list[str] = []
        while queue:
            tid = queue.pop(0)
            if tid in visited:
                continue
            visited.add(tid)
            t = candidate_tasks.get(tid)
            if t is None:
                continue
            for child_id in children_by_parent.get(tid, ()):
                if child_id not in visited:
                    queue.append(child_id)
            if t.continuation_id is not None and t.continuation_id not in visited:
                queue.append(t.continuation_id)
            for wf_id in t.wait_for:
                if wf_id not in visited:
                    queue.append(wf_id)

            if t.status in ("pending", "running", "waiting", "suspended"):
                t.status = "cancelled"
                t.suspend_reason = None
                cancelled_ids.append(t.id)
                staged_events.append(
                    ("task_cancelled", t.id, {"reason": reason})
                )

        staged_events.append(
            (
                "branch_pruned",
                root_id,
                {"reason": reason, "cancelled_task_ids": cancelled_ids},
            )
        )

    def _apply_graph_edits(
        self,
        emitting_task_id: str,
        edits: list[GraphEdit],
    ) -> tuple[Literal["ok", "budget_exceeded", "rejected"], str | None]:
        if not edits:
            return "ok", None

        candidate_tasks = {tid: t.model_copy(deep=True) for tid, t in self.tasks.items()}
        candidate_task_seq = self.task_seq
        staged_events: list[tuple[EventType, str | None, dict[str, Any]]] = []

        try:
            for edit in edits:
                if isinstance(edit, AddTask):
                    parent_id = edit.parent_id if edit.parent_id is not None else emitting_task_id
                    parent = candidate_tasks.get(parent_id)
                    if parent is None:
                        raise _GraphEditError(f"AddTask parent {parent_id!r} does not exist")
                    depth = parent.depth + 1
                    if self.budget.max_depth is not None and depth > self.budget.max_depth:
                        raise _GraphEditBudgetError(f"max_depth={self.budget.max_depth} exceeded")
                    if (
                        self.budget.max_tasks is not None
                        and len(candidate_tasks) + 1 > self.budget.max_tasks
                    ):
                        raise _GraphEditBudgetError(f"max_tasks={self.budget.max_tasks} exceeded")

                    spec = edit.spec
                    if spec.id is not None:
                        if spec.id in candidate_tasks:
                            raise _GraphEditError(f"Duplicate task id: {spec.id!r}")
                        new_id = spec.id
                    else:
                        while True:
                            candidate_task_seq += 1
                            cand_id = f"task_{candidate_task_seq}"
                            if cand_id not in candidate_tasks:
                                new_id = cand_id
                                break

                    deps = list(dict.fromkeys(spec.depends_on))
                    for dep_id in deps:
                        if dep_id == new_id:
                            raise _GraphEditError(f"Task {new_id!r} cannot depend on itself")
                        if dep_id not in candidate_tasks:
                            raise _GraphEditError(
                                f"Task {new_id!r} depends on unknown task {dep_id!r}"
                            )

                    cfg = self.machine._states.get(spec.state)
                    new_task = Task(
                        id=new_id,
                        state=spec.state,
                        input=deepcopy(spec.input),
                        depends_on=deps,
                        parent_id=parent_id,
                        depth=depth,
                        dedup_key=spec.dedup_key,
                        on_dep_failure=spec.on_dep_failure,
                        deterministic=bool(cfg.deterministic) if cfg is not None else False,
                        metadata=deepcopy(spec.metadata),
                    )
                    candidate_tasks[new_id] = new_task
                    staged_events.append(
                        (
                            "task_enqueued",
                            new_id,
                            {
                                "state": new_task.state,
                                "depth": new_task.depth,
                                "parent_id": parent_id,
                                "via_graph_edit": True,
                            },
                        )
                    )

                elif isinstance(edit, UpdateTask):
                    target = candidate_tasks.get(edit.task_id)
                    if target is None:
                        raise _GraphEditError(f"UpdateTask target {edit.task_id!r} does not exist")
                    if target.status != "pending":
                        raise _GraphEditError(
                            f"UpdateTask target {edit.task_id!r} has status {target.status!r}; expected 'pending'"
                        )
                    updated_fields: dict[str, Any] = {}
                    if edit.input is not None:
                        target.input.update(deepcopy(edit.input))
                        updated_fields["input_keys"] = sorted(edit.input.keys())
                    if edit.metadata is not None:
                        target.metadata.update(deepcopy(edit.metadata))
                        updated_fields["metadata_keys"] = sorted(edit.metadata.keys())
                    staged_events.append(("task_updated", target.id, updated_fields))

                elif isinstance(edit, AddDep):
                    target = candidate_tasks.get(edit.task_id)
                    if target is None:
                        raise _GraphEditError(f"AddDep target {edit.task_id!r} does not exist")
                    if edit.dep_id not in candidate_tasks:
                        raise _GraphEditError(f"AddDep dependency {edit.dep_id!r} does not exist")
                    if edit.task_id == edit.dep_id:
                        raise _GraphEditError(f"Task {edit.task_id!r} cannot depend on itself")
                    if target.status not in ("pending", "waiting"):
                        raise _GraphEditError(
                            f"AddDep target {edit.task_id!r} has status {target.status!r}; expected 'pending' or 'waiting'"
                        )
                    if edit.dep_id not in target.depends_on:
                        target.depends_on.append(edit.dep_id)
                    staged_events.append(("dep_added", edit.task_id, {"dep_id": edit.dep_id}))

                elif isinstance(edit, RemoveDep):
                    target = candidate_tasks.get(edit.task_id)
                    if target is None:
                        raise _GraphEditError(f"RemoveDep target {edit.task_id!r} does not exist")
                    if target.status not in ("pending", "waiting", "suspended"):
                        raise _GraphEditError(
                            f"RemoveDep target {edit.task_id!r} has status {target.status!r}"
                        )
                    if edit.dep_id not in target.depends_on:
                        raise _GraphEditError(
                            f"Task {edit.task_id!r} does not depend on {edit.dep_id!r}"
                        )
                    target.depends_on = [d for d in target.depends_on if d != edit.dep_id]
                    staged_events.append(
                        (
                            "dep_removed",
                            edit.task_id,
                            {"dep_id": edit.dep_id, "prune_orphans": edit.prune_orphans},
                        )
                    )
                    if edit.prune_orphans:
                        self._prune_orphans_in_candidate(
                            candidate_tasks,
                            [edit.dep_id],
                            removed_from=edit.task_id,
                            staged_events=staged_events,
                        )

                elif isinstance(edit, PruneBranch):
                    self._prune_branch_in_candidate(
                        candidate_tasks,
                        edit.task_id,
                        reason=edit.reason,
                        staged_events=staged_events,
                    )

            try:
                self._validate_no_cycles(candidate_tasks)
            except ValueError as exc:
                raise _GraphEditError(str(exc)) from exc

        except _GraphEditBudgetError as exc:
            self.tasks[emitting_task_id].status = "pending"
            self.budget_exceeded = True
            return "budget_exceeded", str(exc)
        except _GraphEditError as exc:
            return "rejected", str(exc)

        self.tasks.clear()
        self.tasks.update(candidate_tasks)
        self.task_seq = candidate_task_seq
        for ev_type, ev_tid, ev_payload in staged_events:
            if ev_tid is not None and ev_tid in self.tasks:
                t_obj = self.tasks[ev_tid]
                if ev_type in ("task_enqueued", "task_updated", "dep_added", "dep_removed"):
                    self._record_proc_meta(t_obj, event=ev_type)
                elif ev_type == "task_cancelled":
                    reason = str(ev_payload.get("reason") or "cancelled")
                    self._record_proc_meta(t_obj, event="cancelled")
                    self._record_proc_outcome(t_obj, error=reason)
                    self.proc_store.append_log(
                        t_obj.id,
                        "task_cancelled",
                        ev_payload,
                        attempt=t_obj.attempts,
                    )
            self.emit(ev_type, task_id=ev_tid, payload=ev_payload)
        return "ok", None

    def _apply_transition(self, task_id: str, transition: Transition) -> None:
        if transition.graph_edits:
            edit_status, edit_err = self._apply_graph_edits(task_id, transition.graph_edits)
            if edit_status == "budget_exceeded":
                return
            if edit_status == "rejected":
                task = self.tasks[task_id]
                task.status = "failed"
                task.error = f"GraphEdit rejected: {edit_err}"
                self.emit(
                    "task_failed",
                    task_id=task.id,
                    payload={"error": task.error, "graph_edit_error": True},
                )
                return

        task = self.tasks[task_id]
        if task.status == "cancelled":
            return

        if transition.metadata:
            task.metadata.update(transition.metadata)

        if isinstance(transition, Done):
            output_val, ref = self.store.maybe_spill(
                transition.output,
                self.budget.max_inline_bytes,
            )
            task.output = output_val
            if ref is not None:
                task.spilled_artifact_id = ref.ref_id
            if transition.artifacts:
                seen_ref_ids = {existing.ref_id for existing in task.artifact_refs}
                for art_ref in transition.artifacts:
                    if art_ref.ref_id not in seen_ref_ids:
                        task.artifact_refs.append(art_ref)
                        seen_ref_ids.add(art_ref.ref_id)
            task.error = None
            task.status = "done"
            self._record_proc_meta(task, event="done")
            self._record_proc_outcome(task)
            done_payload: dict[str, Any] = {
                "spilled": ref.ref_id if ref is not None else None,
            }
            if transition.artifacts:
                done_payload["artifacts"] = [a.ref_id for a in transition.artifacts]
            self.emit(
                "task_done",
                task_id=task.id,
                payload=done_payload,
            )
            return

        if isinstance(transition, Suspend):
            task.status = "suspended"
            task.suspend_reason = transition.reason
            task.resume_key = transition.resume_key
            task.complete_on_resume = transition.complete_on_resume
            self._record_proc_meta(task, event="suspended")
            self.proc_store.append_log(
                task.id,
                "task_suspended",
                {"reason": transition.reason, "resume_key": transition.resume_key},
                attempt=task.attempts,
            )
            self.emit(
                "task_suspended",
                task_id=task.id,
                payload={"reason": transition.reason, "resume_key": transition.resume_key},
            )
            return

        if isinstance(transition, Fail):
            cfg = self.machine._states.get(task.state)
            max_retries = cfg.max_retries if cfg is not None else 0
            task.error = transition.error
            if transition.retryable and task.attempts <= max_retries:
                task.status = "pending"
                self._record_proc_meta(task, event="retried")
                self.proc_store.append_log(
                    task.id,
                    "task_retried",
                    {
                        "attempt": task.attempts,
                        "max_retries": max_retries,
                        "error": transition.error,
                    },
                    attempt=task.attempts,
                )
                self.emit(
                    "task_retried",
                    task_id=task.id,
                    payload={
                        "attempt": task.attempts,
                        "max_retries": max_retries,
                        "error": transition.error,
                    },
                )
            else:
                task.status = "failed"
                self._record_proc_meta(task, event="failed")
                self._record_proc_outcome(task)
                self.proc_store.append_log(
                    task.id,
                    "task_failed",
                    {"error": transition.error, "attempts": task.attempts},
                    attempt=task.attempts,
                )
                self.emit(
                    "task_failed",
                    task_id=task.id,
                    payload={"error": transition.error, "attempts": task.attempts},
                )
            return

        # Spawn transition
        children_specs = list(transition.tasks)
        then_spec = transition.then
        eff_join_mode: JoinMode = transition.join if children_specs else "all"

        if not children_specs and then_spec is None:
            task.output = None
            task.status = "done"
            self._record_proc_meta(task, event="done")
            self._record_proc_outcome(task)
            self.emit("task_done", task_id=task.id, payload={"empty_spawn": True})
            return

        new_count = len(children_specs) + (1 if then_spec is not None else 0)
        if (
            children_specs
            and self.budget.max_depth is not None
            and task.depth + 1 > self.budget.max_depth
        ):
            task.status = "pending"
            self.budget_exceeded = True
            return
        if self.budget.max_tasks is not None and len(self.tasks) + new_count > self.budget.max_tasks:
            task.status = "pending"
            self.budget_exceeded = True
            return

        children, then_task = self.enqueue_batch(
            children_specs,
            parent_id=task.id,
            depth=task.depth + 1,
            then_depth=task.depth,
            then_spec=then_spec,
            join_mode=eff_join_mode,
        )
        child_ids = [c.id for c in children]
        task.status = "waiting"
        task.join_mode = eff_join_mode
        self._record_proc_meta(task, event="spawned")
        self.proc_store.append_log(
            task.id,
            "task_spawned",
            {
                "children": child_ids,
                "then": then_task.id if then_task is not None else None,
                "join": eff_join_mode,
            },
            attempt=task.attempts,
        )
        if eff_join_mode == "any":
            task.wait_for = child_ids
            if then_task is not None:
                task.continuation_id = then_task.id
            self.emit(
                "task_spawned",
                task_id=task.id,
                payload={
                    "children": child_ids,
                    "then": then_task.id if then_task is not None else None,
                    "join": "any",
                },
            )
        elif then_task is not None:
            task.continuation_id = then_task.id
            self.emit(
                "task_spawned",
                task_id=task.id,
                payload={"children": child_ids, "then": then_task.id},
            )
        else:
            task.wait_for = child_ids
            self.emit(
                "task_spawned",
                task_id=task.id,
                payload={"children": child_ids, "then": None},
            )

    def _wall_clock_exceeded(self) -> bool:
        if self.budget.max_wall_clock_s is None:
            return False
        return (time.monotonic() - self._start_monotonic) > self.budget.max_wall_clock_s

    def _total_usage(self) -> Usage:
        total = Usage()
        for task in self.tasks.values():
            total = total.add(task.usage)
        return total

    def _usage_budget_exceeded(self) -> bool:
        if self.budget.max_tokens is None and self.budget.max_cost_usd is None:
            return False
        total = self._total_usage()
        if self.budget.max_tokens is not None and total.total_tokens > self.budget.max_tokens:
            return True
        if self.budget.max_cost_usd is not None and total.cost_usd > self.budget.max_cost_usd:
            return True
        return False

    def run_loop(self) -> RunResult:
        with ThreadPoolExecutor(max_workers=self.max_concurrent) as executor:
            while self.tasks[self.root_task_id].status not in ("done", "failed", "cancelled"):
                if self._wall_clock_exceeded() or self._usage_budget_exceeded():
                    self.budget_exceeded = True
                    break

                wave = self._select_ready_wave()
                if self.tasks[self.root_task_id].status in ("done", "failed", "cancelled"):
                    break
                if not wave:
                    break

                if self._wall_clock_exceeded() or self._usage_budget_exceeded():
                    self.budget_exceeded = True
                    break

                for task in wave:
                    task.status = "running"
                    task.attempts += 1
                    self._record_proc_meta(task, event="started")
                    self.proc_store.append_log(
                        task.id,
                        "task_started",
                        {"state": task.state, "attempt": task.attempts},
                        attempt=task.attempts,
                    )
                    self.emit(
                        "task_started",
                        task_id=task.id,
                        payload={"state": task.state, "attempt": task.attempts},
                    )

                wave_graph = self._build_graph_view()
                futures: list[tuple[str, Future[tuple[Transition, float, Usage]]]] = []
                for task in wave:
                    if task.on_dep_failure == "deliver":
                        deps: dict[str, Any] = {
                            dep_id: DepOutcome(
                                task_id=dep_id,
                                status=self.tasks[dep_id].status,  # type: ignore[arg-type]
                                output=(
                                    self.tasks[dep_id].output
                                    if self.tasks[dep_id].status == "done"
                                    else None
                                ),
                                error=self.tasks[dep_id].error,
                            )
                            for dep_id in task.depends_on
                        }
                    else:
                        deps = {dep_id: self.tasks[dep_id].output for dep_id in task.depends_on}
                    snapshot = task.model_copy(deep=True)
                    futures.append(
                        (task.id, executor.submit(self._execute_task, snapshot, deps, wave_graph))
                    )

                for task_id, future in futures:
                    transition, elapsed_ms, recorded_usage = future.result()
                    task = self.tasks[task_id]
                    task.duration_ms += elapsed_ms
                    task.usage = task.usage.add(recorded_usage)
                    if isinstance(transition, Done) and transition.usage is not None:
                        task.usage = task.usage.add(transition.usage)
                    if task.status == "cancelled" or self._has_cancelled_ancestor(task):
                        if task.status != "cancelled":
                            task.status = "cancelled"
                            self._record_proc_meta(task, event="cancelled")
                            self._record_proc_outcome(task, error="ancestor_cancelled")
                            self.emit(
                                "task_cancelled",
                                task_id=task.id,
                                payload={"reason": "ancestor_cancelled"},
                            )
                    else:
                        self._apply_transition(task_id, transition)

                self.propagate_pops()
                if self._usage_budget_exceeded():
                    self.budget_exceeded = True
                self.save_checkpoint()

                if self.budget_exceeded:
                    break

        root_task = self.tasks[self.root_task_id]
        suspended_ids = [tid for tid, t in self.tasks.items() if t.status == "suspended"]
        failed_ids = [tid for tid, t in self.tasks.items() if t.status == "failed"]
        cancelled_ids = [tid for tid, t in self.tasks.items() if t.status == "cancelled"]
        total_usage = self._total_usage()

        if self.budget_exceeded:
            status: Any = "budget_exceeded"
        elif root_task.status == "done":
            status = "done"
        elif root_task.status in ("failed", "cancelled"):
            status = "failed"
        elif suspended_ids:
            status = "suspended"
        elif failed_ids:
            status = "failed"
        else:
            status = "failed"

        wall_clock_ms = (time.monotonic() - self._start_monotonic) * 1000.0
        self.emit(
            "run_finished",
            task_id=self.root_task_id,
            payload={"status": status, "wall_clock_ms": wall_clock_ms},
        )
        self.save_checkpoint()

        return RunResult(
            run_id=self.run_id,
            status=status,
            root_task_id=self.root_task_id,
            output=root_task.output if status == "done" else None,
            tasks=self.tasks,
            suspended_task_ids=suspended_ids,
            failed_task_ids=failed_ids,
            cancelled_task_ids=cancelled_ids,
            usage=total_usage,
            run_dir=self.run_dir,
            wall_clock_ms=wall_clock_ms,
        )


class StateMachine:
    """Pushdown Automaton + Dependency DAG state machine orchestrator."""

    def __init__(self) -> None:
        self._states: dict[str, StateConfig] = {}

    def register_state(
        self,
        name: str,
        fn: Callable[[Task, dict[str, Any], TaskContext], Transition],
        *,
        deterministic: bool = False,
        max_retries: int = 0,
        deduplicate: bool = False,
    ) -> StateConfig:
        """Register a state handler imperatively."""
        if name in self._states:
            raise ValueError(f"State {name!r} is already registered")
        cfg = StateConfig(
            name=name,
            fn=fn,
            deterministic=deterministic,
            max_retries=max_retries,
            deduplicate=deduplicate,
        )
        self._states[name] = cfg
        return cfg

    def state(
        self,
        name: str,
        *,
        deterministic: bool = False,
        max_retries: int = 0,
        deduplicate: bool = False,
    ) -> Callable[[F], F]:
        """Decorator registering a state handler on this StateMachine."""

        def decorator(fn: F) -> F:
            self.register_state(
                name,
                fn,
                deterministic=deterministic,
                max_retries=max_retries,
                deduplicate=deduplicate,
            )
            return fn

        return decorator

    def run(
        self,
        root: TaskSpec,
        *,
        run_dir: str | Path | None = None,
        max_concurrent: int = 4,
        budget: RunBudget | None = None,
        on_event: Callable[[Event], None] | None = None,
    ) -> RunResult:
        """Execute a root TaskSpec to completion, suspension, failure, or budget limit."""
        resolved_budget = budget or RunBudget()
        run_id = f"run_{uuid.uuid4().hex[:12]}"

        resolved_run_dir: str | None = None
        checkpoint: CheckpointStore | None = None
        if run_dir is not None:
            run_path = Path(run_dir)
            resolved_run_dir = str(run_path)
            checkpoint = CheckpointStore(run_path)
            if checkpoint.events_path.exists():
                checkpoint.events_path.write_text("", encoding="utf-8")
            store = ArtifactStore(run_path / "artifacts")
            proc_store = ProcStore(run_path / "proc", reset=True)
        else:
            store = ArtifactStore(None)
            proc_store = ProcStore(None)

        session = _RunSession(
            machine=self,
            run_id=run_id,
            root_task_id=root.id or "task_1",
            tasks={},
            store=store,
            checkpoint=checkpoint,
            proc_store=proc_store,
            budget=resolved_budget,
            max_concurrent=max_concurrent,
            on_event=on_event,
            run_dir=resolved_run_dir,
        )

        if (resolved_budget.max_tasks is not None and resolved_budget.max_tasks < 1) or (
            resolved_budget.max_depth is not None and resolved_budget.max_depth < 0
        ):
            root_tasks, _ = session.enqueue_batch([root], parent_id=None, depth=0)
            session.root_task_id = root_tasks[0].id
            session.budget_exceeded = True
            session.save_checkpoint()
            session.emit(
                "run_finished",
                task_id=session.root_task_id,
                payload={"status": "budget_exceeded", "wall_clock_ms": 0.0},
            )
            return RunResult(
                run_id=run_id,
                status="budget_exceeded",
                root_task_id=session.root_task_id,
                output=None,
                tasks=session.tasks,
                run_dir=resolved_run_dir,
                wall_clock_ms=0.0,
            )

        root_tasks, _ = session.enqueue_batch([root], parent_id=None, depth=0)
        session.root_task_id = root_tasks[0].id
        session.save_checkpoint()
        return session.run_loop()

    def resume(
        self,
        run_dir: str | Path,
        *,
        resume_inputs: dict[str, Any] | None = None,
        max_concurrent: int = 4,
        budget: RunBudget | None = None,
        on_event: Callable[[Event], None] | None = None,
    ) -> RunResult:
        """Resume a checkpointed run from ``run_dir``, recovering crashes and suspensions."""
        run_path = Path(run_dir)
        checkpoint = CheckpointStore(run_path)
        snapshot = checkpoint.load_state()
        if snapshot is None:
            raise FileNotFoundError(f"No checkpoint state found in {run_path}")

        store = ArtifactStore(run_path / "artifacts")
        proc_store = ProcStore(run_path / "proc", reset=False)
        tasks = {
            tid: Task.model_validate(tdata)
            for tid, tdata in snapshot.get("tasks", {}).items()
        }
        resolved_budget = (
            budget
            if budget is not None
            else RunBudget.model_validate(snapshot.get("budget", {}))
        )
        prior_events = checkpoint.load_events()
        event_seq = max(int(snapshot.get("event_seq", 0)), len(prior_events))
        task_seq = int(snapshot.get("task_seq", len(tasks)))

        session = _RunSession(
            machine=self,
            run_id=str(snapshot["run_id"]),
            root_task_id=str(snapshot["root_task_id"]),
            tasks=tasks,
            store=store,
            checkpoint=checkpoint,
            proc_store=proc_store,
            budget=resolved_budget,
            max_concurrent=max_concurrent,
            on_event=on_event,
            task_seq=task_seq,
            event_seq=event_seq,
            run_dir=str(run_path),
        )

        # Recover mid-flight crashed tasks without touching already-done tasks.
        for task in session.tasks.values():
            if task.status == "running":
                task.status = "pending"
                session._record_proc_meta(task, event="crash_requeued")
                session.proc_store.append_log(
                    task.id,
                    "task_requeued",
                    {"reason": "crash_recovery"},
                    attempt=task.attempts,
                )

        # Apply external resume_inputs to suspended tasks.
        if resume_inputs:
            for task in session.tasks.values():
                if task.status != "suspended":
                    continue
                matched = False
                value: Any = None
                if task.id in resume_inputs:
                    matched = True
                    value = resume_inputs[task.id]
                elif task.resume_key is not None and task.resume_key in resume_inputs:
                    matched = True
                    value = resume_inputs[task.resume_key]

                if not matched:
                    continue

                if task.complete_on_resume:
                    output_val, ref = store.maybe_spill(
                        value,
                        resolved_budget.max_inline_bytes,
                    )
                    task.output = output_val
                    if ref is not None:
                        task.spilled_artifact_id = ref.ref_id
                    task.suspend_reason = None
                    task.status = "done"
                    session._record_proc_meta(task, event="done")
                    session._record_proc_outcome(task)
                    session.proc_store.append_log(
                        task.id,
                        "task_resumed_done",
                        {"resumed": True},
                        attempt=task.attempts,
                    )
                    session.emit(
                        "task_done",
                        task_id=task.id,
                        payload={"resumed": True},
                    )
                else:
                    task.resume_data = value
                    task.suspend_reason = None
                    task.status = "pending"
                    session._record_proc_meta(task, event="resumed")
                    session.proc_store.append_log(
                        task.id,
                        "task_resumed",
                        {"resumed": True},
                        attempt=task.attempts,
                    )

        session.propagate_pops()
        session.save_checkpoint()
        return session.run_loop()
