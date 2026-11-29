"""L2 Dynamic Solver compiled onto L1 StateMachine (`plan -> execute_task / ask_user / verify -> replan`)."""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ares.ext.llm.base import LLMClient, LLMMessage, LLMResponse
from ares.ext.memory.base import Note, NoteIndex
from ares.ext.memory.jsonl import JsonlNoteIndex
from ares.ext.solver.models import (
    CancelToken,
    InputRequest,
    LogicalGraphSnapshot,
    LogicalTaskKind,
    LogicalTaskNode,
    ProblemSpec,
    SolveResult,
    SolverConfig,
    SolverEvent,
    SolverEventType,
    SolveStats,
    SolveStatus,
    SpecValidationError,
    ValidationReport,
    VerificationResult,
)
from ares.ext.solver.protocol import (
    DEFAULT_MAX_PROMPT_CHARS,
    NoteDraft,
    PlanDecision,
    PlannedTask,
    compile_plan_to_tasks,
    run_plan_step,
    run_replan_step,
    run_worker_tool_loop,
    validate_worker_scope,
)
from ares.ext.solver.validation import validate as validate_spec
from ares.ext.solver.verifier import CommandVerifier, Verifier, VerifyContext
from ares.ext.tools.base import Tool
from ares.machine import StateMachine, TaskContext
from ares.store import ArtifactStore, CheckpointStore, _atomic_write_bytes
from ares.types import (
    DepOutcome,
    Done,
    Fail,
    GraphEdit,
    PruneBranch,
    RemoveDep,
    RunBudget,
    RunResult,
    Spawn,
    Suspend,
    Task,
    TaskSpec,
    Transition,
    Usage,
)

_AUTO_ROLLUP_THRESHOLD = 20


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _budget_precheck_reason(budget: RunBudget, cancel_token: CancelToken | None) -> str | None:
    if cancel_token is not None and cancel_token.is_cancelled:
        return cancel_token.reason or "cancelled_by_caller"
    if budget.max_tasks <= 0:
        return f"Budget exhausted: max_tasks={budget.max_tasks}"
    if budget.max_tokens is not None and budget.max_tokens <= 0:
        return f"Budget exhausted: max_tokens={budget.max_tokens}"
    if budget.max_cost_usd is not None and budget.max_cost_usd <= 0:
        return f"Budget exhausted: max_cost_usd={budget.max_cost_usd}"
    if budget.max_wall_clock_s <= 0:
        return f"Budget exhausted: max_wall_clock_s={budget.max_wall_clock_s}"
    return None


class StubLLMClient:
    """Deterministic offline LLMClient used by CLI defaults and tests."""

    def __init__(self, response: str | dict[str, Any] | None = None) -> None:
        if response is None:
            payload: dict[str, Any] = {"action": "propose", "candidate": "stub_candidate"}
            self._text = json.dumps(payload)
        elif isinstance(response, dict):
            self._text = json.dumps(response)
        else:
            self._text = str(response)

    def complete(
        self,
        messages: Sequence[LLMMessage],
        *,
        system: str | None = None,
        response_model: type[Any] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        _ = (messages, system, response_model, temperature, max_tokens)
        return LLMResponse(text=self._text)


class _BundleWriter:
    """Manages <run_dir> atomic snapshots and append-only solver_events.jsonl."""

    def __init__(self, run_dir: Path | None, run_id: str, initial_seq: int = 0) -> None:
        self.run_dir = run_dir
        self.run_id = run_id
        self.seq = initial_seq
        self._lock = threading.Lock()

    def reset_event_log(self) -> None:
        if self.run_dir is not None:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            events_file = self.run_dir / "solver_events.jsonl"
            if events_file.exists():
                events_file.unlink()

    def emit(
        self,
        event_type: SolverEventType,
        *,
        task_id: str | None = None,
        payload: dict[str, Any] | None = None,
        on_event: Callable[[SolverEvent], None] | None = None,
    ) -> SolverEvent:
        with self._lock:
            self.seq += 1
            event = SolverEvent(
                seq=self.seq,
                timestamp=_now_iso(),
                event_type=event_type,
                task_id=task_id,
                payload=payload or {},
            )
            if self.run_dir is not None:
                self.run_dir.mkdir(parents=True, exist_ok=True)
                events_file = self.run_dir / "solver_events.jsonl"
                with events_file.open("a", encoding="utf-8") as handle:
                    handle.write(event.model_dump_json() + "\n")
                    handle.flush()
        if on_event is not None:
            on_event(event)
        return event

    def persist_bundle(
        self,
        *,
        result: SolveResult,
        graph: LogicalGraphSnapshot,
        solver_meta: dict[str, Any],
    ) -> None:
        if self.run_dir is None:
            return
        self.run_dir.mkdir(parents=True, exist_ok=True)
        graph.updated_at = _now_iso()
        _atomic_write_bytes(
            self.run_dir / "graph.json",
            (graph.model_dump_json(indent=2) + "\n").encode("utf-8"),
        )
        _atomic_write_bytes(
            self.run_dir / "result.json",
            (result.model_dump_json(indent=2) + "\n").encode("utf-8"),
        )
        _atomic_write_bytes(
            self.run_dir / ".solver_state.json",
            (json.dumps(solver_meta, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
        )


class _SolverRuntime:
    """Mutable per-run L2 coordinator wired into L1 StateMachine handlers."""

    def __init__(
        self,
        *,
        solver: Solver,
        run_id: str,
        run_path: Path | None,
        spec: ProblemSpec,
        verifier: Verifier,
        budget: RunBudget,
        store: ArtifactStore,
        notes: NoteIndex,
        writer: _BundleWriter,
        graph: LogicalGraphSnapshot,
        stats: SolveStats,
        usage_by_role: dict[str, Usage],
        on_event: Callable[[SolverEvent], None] | None,
        on_input_request: Callable[[InputRequest], Any] | None,
        cancel_token: CancelToken | None,
        best_candidate: Any = None,
        best_verification: VerificationResult | None = None,
        verified_solution: Any = None,
        verified_result: VerificationResult | None = None,
        pending_inputs: dict[str, InputRequest] | None = None,
        node_counter: int = 0,
        note_counter: int = 0,
        unrolled_notes: list[str] | None = None,
    ) -> None:
        self.solver = solver
        self.run_id = run_id
        self.run_path = run_path
        self.spec = spec
        self.verifier = verifier
        self.budget = budget
        self.store = store
        self.notes = notes
        self.writer = writer
        self.graph = graph
        self.stats = stats
        self.usage_by_role = usage_by_role
        self.on_event = on_event
        self.on_input_request = on_input_request
        self.cancel_token = cancel_token
        self.best_candidate = best_candidate
        self.best_verification = best_verification
        self.verified_solution = verified_solution
        self.verified_result = verified_result
        self.pending_inputs: dict[str, InputRequest] = dict(pending_inputs or {})
        self._node_counter = node_counter
        self._note_counter = note_counter
        self._unrolled_notes: list[str] = list(unrolled_notes or [])
        self._lock = threading.Lock()

    def next_num(self) -> int:
        with self._lock:
            self._node_counter += 1
            return self._node_counter

    def add_role_usage(self, role: str, delta: Usage) -> None:
        with self._lock:
            cur = self.usage_by_role.get(role, Usage())
            self.usage_by_role[role] = cur.add(delta)

    def emit(
        self,
        event_type: SolverEventType,
        *,
        task_id: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        self.writer.emit(
            event_type,
            task_id=task_id,
            payload=payload,
            on_event=self.on_event,
        )

    def upsert_node(
        self,
        node: LogicalTaskNode,
        *,
        emit_added: bool = False,
    ) -> None:
        with self._lock:
            existed = node.id in self.graph.nodes
            self.graph.nodes[node.id] = node
            if not existed:
                self.stats.tasks_total += 1
        if emit_added and not existed:
            self.emit("task_added", task_id=node.id, payload={"kind": node.kind})

    def update_node(
        self,
        task_id: str,
        *,
        status: Any = None,
        summary: str | None = None,
        error: str | None = None,
        artifact_refs: Sequence[str] = (),
    ) -> None:
        with self._lock:
            node = self.graph.nodes.get(task_id)
            if node is None:
                return
            if status is not None:
                prev = node.status
                node.status = status
                if prev != status:
                    if status == "done":
                        self.stats.tasks_completed += 1
                    elif status == "failed":
                        self.stats.tasks_failed += 1
                    elif status == "cancelled":
                        self.stats.tasks_pruned += 1
            if summary is not None:
                node.summary = summary
            if error is not None:
                node.error = error
            for ref_id in artifact_refs:
                if ref_id not in node.artifact_refs:
                    node.artifact_refs.append(ref_id)

    def publish_note(self, draft: NoteDraft, *, task_id: str) -> Note:
        with self._lock:
            self._note_counter += 1
            nid = draft.note_id or f"note_{self._note_counter}"
            note = Note(
                note_id=nid,
                title=draft.title,
                summary=draft.summary,
                tags=list(draft.tags),
                task_id=task_id,
                artifact_refs=list(draft.artifact_refs),
                metadata=dict(draft.metadata),
            )
            self.notes.put(note)
            self.stats.notes_written += 1
            self._unrolled_notes.append(note.note_id)
            should_rollup = len(self._unrolled_notes) >= _AUTO_ROLLUP_THRESHOLD
            batch = list(self._unrolled_notes) if should_rollup else []
            if should_rollup:
                self._unrolled_notes.clear()
                self._note_counter += 1
                rollup_id = f"rollup_{self._note_counter}"
            else:
                rollup_id = ""

        self.emit(
            "note_published",
            task_id=task_id,
            payload={"note_id": note.note_id, "title": note.title},
        )
        if batch:
            collected_titles: list[str] = []
            collected_refs: list[str] = []
            for bnid in batch:
                bnote = self.notes.get(bnid)
                if bnote is not None:
                    collected_titles.append(f"{bnote.title}: {bnote.summary[:80]}")
                    for r in bnote.artifact_refs:
                        if r not in collected_refs:
                            collected_refs.append(r)
            rollup_summary = "; ".join(collected_titles)[:600]
            self.notes.rollup(
                batch,
                Note(
                    note_id=rollup_id,
                    title=f"Rollup of {len(batch)} notes",
                    summary=rollup_summary,
                    tags=["rollup"],
                    task_id=task_id,
                    artifact_refs=collected_refs[:12],
                ),
            )
        return note

    def sync_graph_statuses_from_l1(self, l1_tasks: dict[str, Task]) -> None:
        with self._lock:
            for tid, l1_task in l1_tasks.items():
                node = self.graph.nodes.get(tid)
                if node is None:
                    continue
                if node.status != l1_task.status:
                    prev = node.status
                    node.status = l1_task.status
                    if prev != l1_task.status:
                        if l1_task.status == "done":
                            self.stats.tasks_completed += 1
                        elif l1_task.status == "failed":
                            self.stats.tasks_failed += 1
                        elif l1_task.status == "cancelled":
                            self.stats.tasks_pruned += 1
                if l1_task.error and not node.error:
                    node.error = l1_task.error
                node.depends_on = list(l1_task.depends_on)

    def build_machine(self) -> StateMachine:
        machine = StateMachine()
        solver = self.solver
        max_prompt_chars = getattr(solver.config, "max_prompt_chars", DEFAULT_MAX_PROMPT_CHARS)

        @machine.state("plan")
        def plan_state(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Transition:
            _ = deps
            wave = int(task.input.get("wave", 1))
            self.upsert_node(
                LogicalTaskNode(
                    id=task.id,
                    title=f"Plan wave {wave}",
                    instructions=f"Decompose goal: {self.spec.goal}",
                    kind="plan",
                    status="running",
                    depends_on=list(task.depends_on),
                ),
                emit_added=True,
            )
            self.emit("task_started", task_id=task.id, payload={"role": "planner"})

            note_hits = self.notes.search(self.spec.goal, limit=5)
            decision, call_usage = run_plan_step(
                solver.planner_llm,
                self.spec,
                tools=solver.tools,
                note_hits=note_hits,
                max_prompt_chars=max_prompt_chars,
            )
            ctx.record_usage(
                prompt_tokens=call_usage.prompt_tokens,
                completion_tokens=call_usage.completion_tokens,
                total_tokens=call_usage.total_tokens,
                llm_calls=call_usage.llm_calls,
                cost_usd=call_usage.cost_usd,
            )
            self.add_role_usage("planner", call_usage)

            if not decision.tasks:
                decision = PlanDecision(
                    summary=decision.summary or "Initial plan created.",
                    tasks=[
                        PlannedTask(
                            id=f"work_{self.next_num()}",
                            title=f"Worker step {wave}",
                            instructions=self.spec.goal,
                            kind="work",
                        )
                    ],
                )

            existing = set(ctx.graph)
            prefix = "" if not any(t.id in existing for t in decision.tasks) else f"w{wave}_{self.next_num()}_"
            child_specs = compile_plan_to_tasks(
                decision,
                wave_prefix=prefix,
                existing_ids=existing,
            )
            replan_id = f"replan_{self.next_num()}"
            while replan_id in existing or any(s.id == replan_id for s in child_specs):
                replan_id = f"replan_{self.next_num()}"

            plan_summary = decision.summary or "Initial plan created."
            self.update_node(task.id, status="done", summary=plan_summary)
            self.emit("plan_created", task_id=task.id, payload={"summary": plan_summary})
            self.emit("task_completed", task_id=task.id, payload={"kind": "plan"})

            for cs in child_specs:
                kind: LogicalTaskKind = "user_input" if cs.state == "ask_user" else (
                    "combine" if cs.metadata.get("kind") == "combine" else "work"
                )
                self.upsert_node(
                    LogicalTaskNode(
                        id=cs.id or f"task_{self.next_num()}",
                        title=str(cs.metadata.get("title") or cs.id),
                        instructions=str(cs.metadata.get("instructions") or self.spec.goal),
                        kind=kind,
                        status="pending",
                        depends_on=list(cs.depends_on),
                    ),
                    emit_added=True,
                )

            return Spawn(
                tasks=child_specs,
                then=TaskSpec(
                    id=replan_id,
                    state="replan",
                    on_dep_failure="deliver",
                    input={"wave": wave},
                    metadata={"kind": "replan"},
                ),
            )

        @machine.state("ask_user")
        def ask_user_state(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Transition:
            _ = (deps, ctx)
            req_raw = dict(task.input.get("request") or {})
            req_raw.setdefault("request_id", f"req_{task.id}")
            req_raw.setdefault("prompt", str(task.input.get("instructions") or "Clarification required"))
            req_raw["task_id"] = task.id
            req = InputRequest.model_validate(req_raw)

            self.upsert_node(
                LogicalTaskNode(
                    id=task.id,
                    title=str(task.input.get("title") or f"User input ({req.request_id})"),
                    instructions=req.prompt,
                    kind="user_input",
                    status="running",
                    depends_on=list(task.depends_on),
                    metadata={"request_id": req.request_id},
                ),
                emit_added=True,
            )
            self.emit("task_started", task_id=task.id, payload={"role": "user_io"})
            self.emit("input_requested", task_id=task.id, payload=req.model_dump())

            if self.on_input_request is not None:
                answer = self.on_input_request(req)
                self.emit(
                    "input_received",
                    task_id=task.id,
                    payload={"request_id": req.request_id, "value": answer},
                )
                self.update_node(task.id, status="done", summary=f"Answered {req.request_id}")
                self.emit("task_completed", task_id=task.id, payload={"kind": "user_input"})
                return Done(output=answer)

            with self._lock:
                self.pending_inputs[req.request_id] = req
            self.update_node(task.id, status="suspended", summary=f"Awaiting {req.request_id}")
            return Suspend(
                reason=req.prompt,
                resume_key=req.request_id,
                complete_on_resume=True,
            )

        @machine.state("execute_task")
        def execute_task_state(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Transition:
            if (self.cancel_token is not None and self.cancel_token.is_cancelled) or (
                self.verified_result is not None
            ):
                self.update_node(task.id, status="cancelled", summary="Skipped after solution verified")
                return Done(output={"skipped": True})

            instructions = str(task.input.get("instructions") or self.spec.goal)
            title = str(task.input.get("title") or task.id)
            raw_kind = task.input.get("kind", "work")
            node_kind: LogicalTaskKind = "combine" if raw_kind == "combine" else "work"

            self.upsert_node(
                LogicalTaskNode(
                    id=task.id,
                    title=title,
                    instructions=instructions,
                    kind=node_kind,
                    status="running",
                    depends_on=list(task.depends_on),
                ),
                emit_added=True,
            )
            self.emit("task_started", task_id=task.id, payload={"role": "worker"})

            deps_summary: dict[str, Any] = {}
            for dep_id, val in deps.items():
                if isinstance(val, DepOutcome):
                    deps_summary[dep_id] = {
                        "status": val.status,
                        "output": val.output,
                        "error": val.error,
                    }
                else:
                    deps_summary[dep_id] = val
            if task.resume_data is not None:
                deps_summary["__user_input__"] = task.resume_data

            graph_summary = [
                {
                    "id": s.id,
                    "state": s.state,
                    "status": s.status,
                    "depends_on": list(s.depends_on),
                }
                for s in ctx.graph.tasks()[:20]
            ]

            action, _tool_trace, call_usage = run_worker_tool_loop(
                solver.worker_llm,
                spec=self.spec,
                task_id=task.id,
                instructions=instructions,
                deps_summary=deps_summary,
                graph_summary=graph_summary,
                tools=solver.tools,
                note_index=self.notes,
                store=ctx.store,
                run_dir=self.run_path,
                max_prompt_chars=max_prompt_chars,
            )
            ctx.record_usage(
                prompt_tokens=call_usage.prompt_tokens,
                completion_tokens=call_usage.completion_tokens,
                total_tokens=call_usage.total_tokens,
                llm_calls=call_usage.llm_calls,
                cost_usd=call_usage.cost_usd,
            )
            self.add_role_usage("worker", call_usage)

            if action.note is not None:
                self.publish_note(action.note, task_id=task.id)

            allowed_drop_targets: list[str] = []
            for dep_snap in ctx.graph.dependents(task.id):
                if dep_snap.status in ("pending", "waiting", "suspended"):
                    allowed_drop_targets.extend(dep_snap.depends_on)
            scope_ok, scope_err = validate_worker_scope(
                action,
                worker_task_id=task.id,
                worker_depends_on=task.depends_on,
                allowed_drop_targets=allowed_drop_targets,
            )
            if not scope_ok:
                err_msg = scope_err or "Worker mutation out of local scope."
                self.update_node(task.id, status="failed", error=err_msg)
                self.emit("task_failed", task_id=task.id, payload={"error": err_msg})
                return Fail(error=err_msg, retryable=False)

            local_edits: list[GraphEdit] = []
            if action.remove_dep_id is not None:
                drop_id = action.remove_dep_id
                consumers = [
                    s
                    for s in ctx.graph.dependents(drop_id)
                    if s.status in ("pending", "waiting", "suspended")
                ]
                for consumer in consumers:
                    local_edits.append(
                        RemoveDep(
                            task_id=consumer.id,
                            dep_id=drop_id,
                            prune_orphans=action.prune_orphans,
                        )
                    )
                    self.emit(
                        "dep_removed",
                        task_id=consumer.id,
                        payload={"dep_id": drop_id, "prune_orphans": action.prune_orphans},
                    )
                if action.prune_orphans:
                    drop_snap = ctx.graph.get(drop_id)
                    if drop_snap is not None and drop_snap.status in ("pending", "waiting", "suspended"):
                        self.update_node(drop_id, status="cancelled", summary="Orphan pruned")
                        self.emit(
                            "branch_pruned",
                            task_id=drop_id,
                            payload={"reason": "orphan_pruned"},
                        )

            if action.action == "ask_user":
                draft = action.input_request
                req = InputRequest(
                    request_id=draft.request_id if draft is not None else f"req_{task.id}",
                    task_id=task.id,
                    prompt=draft.prompt if draft is not None else "Clarification required",
                    kind=draft.kind if draft is not None else "text",
                    choices=draft.choices if draft is not None else None,
                    input_schema=draft.input_schema if draft is not None else None,
                    default=draft.default if draft is not None else None,
                    required=draft.required if draft is not None else True,
                )
                self.emit("input_requested", task_id=task.id, payload=req.model_dump())
                if self.on_input_request is not None:
                    answer = self.on_input_request(req)
                    self.emit(
                        "input_received",
                        task_id=task.id,
                        payload={"request_id": req.request_id, "value": answer},
                    )
                    cont_id = f"{task.id}_resumed_{self.next_num()}"
                    self.upsert_node(
                        LogicalTaskNode(
                            id=cont_id,
                            title=f"Continue {title}",
                            instructions=f"{instructions}\nUser provided {req.request_id}={json.dumps(answer, ensure_ascii=False)}",
                            kind="work",
                            status="pending",
                            depends_on=[task.id],
                        ),
                        emit_added=True,
                    )
                    self.update_node(task.id, status="done", summary=f"Answered {req.request_id}")
                    self.emit("task_completed", task_id=task.id, payload={"kind": "work"})
                    return Spawn(
                        tasks=[],
                        then=TaskSpec(
                            id=cont_id,
                            state="execute_task",
                            input={
                                "title": f"Continue {title}",
                                "instructions": f"{instructions}\nUser input ({req.request_id}): {json.dumps(answer, ensure_ascii=False)}",
                                "kind": "work",
                            },
                        ),
                        graph_edits=local_edits,
                    )

                with self._lock:
                    self.pending_inputs[req.request_id] = req
                self.update_node(task.id, status="suspended", summary=f"Awaiting {req.request_id}")
                return Suspend(
                    reason=req.prompt,
                    resume_key=req.request_id,
                    complete_on_resume=False,
                    graph_edits=local_edits,
                )

            if action.action == "fail":
                err_msg = action.error or "Worker reported unrecoverable failure."
                self.update_node(task.id, status="failed", error=err_msg)
                self.emit("task_failed", task_id=task.id, payload={"error": err_msg})
                return Fail(error=err_msg, retryable=False, graph_edits=local_edits)

            if action.action == "enqueue_subtask":
                sub = action.subtask
                if sub is None:
                    err_msg = "enqueue_subtask requires a subtask payload."
                    self.update_node(task.id, status="failed", error=err_msg)
                    self.emit("task_failed", task_id=task.id, payload={"error": err_msg})
                    return Fail(error=err_msg, retryable=False, graph_edits=local_edits)

                sub_id = sub.id if sub.id and sub.id not in ctx.graph else f"sub_{self.next_num()}"
                if sub.kind == "user_input":
                    req_dict = (
                        sub.input_request.model_dump()
                        if sub.input_request is not None
                        else {"request_id": f"req_{sub_id}", "prompt": sub.instructions, "kind": "text", "required": True}
                    )
                    sub_spec = TaskSpec(
                        id=sub_id,
                        state="ask_user",
                        depends_on=list(sub.depends_on),
                        input={"request": req_dict, "title": sub.title, "instructions": sub.instructions},
                    )
                else:
                    sub_spec = TaskSpec(
                        id=sub_id,
                        state="execute_task",
                        depends_on=list(sub.depends_on),
                        input={"title": sub.title, "instructions": sub.instructions, "kind": "work"},
                    )
                self.upsert_node(
                    LogicalTaskNode(
                        id=sub_id,
                        title=sub.title,
                        instructions=sub.instructions,
                        kind="user_input" if sub.kind == "user_input" else "work",
                        status="pending",
                        depends_on=list(sub.depends_on),
                    ),
                    emit_added=True,
                )
                cont_id = f"{task.id}_cont_{self.next_num()}"
                self.upsert_node(
                    LogicalTaskNode(
                        id=cont_id,
                        title=f"Resume {title}",
                        instructions=instructions,
                        kind="work",
                        status="pending",
                        depends_on=[sub_id],
                    ),
                    emit_added=True,
                )
                self.update_node(task.id, status="done", summary=f"Enqueued {sub_id}")
                self.emit("task_completed", task_id=task.id, payload={"kind": "work"})
                return Spawn(
                    tasks=[sub_spec],
                    then=TaskSpec(
                        id=cont_id,
                        state="execute_task",
                        on_dep_failure="deliver",
                        input={"title": f"Resume {title}", "instructions": instructions, "kind": "work"},
                    ),
                    graph_edits=local_edits,
                )

            if action.action == "drop_dep" or action.action == "note_only":
                summary_txt = action.summary or (
                    f"Dropped dependency {action.remove_dep_id}"
                    if action.action == "drop_dep"
                    else "Published discovery note"
                )
                self.update_node(task.id, status="done", summary=summary_txt)
                self.emit("task_completed", task_id=task.id, payload={"kind": node_kind})
                return Done(
                    output={"summary": summary_txt, "dropped_dep": action.remove_dep_id},
                    graph_edits=local_edits,
                )

            inline_cand, spilled_ref = ctx.store.maybe_spill(
                action.candidate,
                self.budget.max_inline_bytes,
            )
            art_refs = [spilled_ref.ref_id] if spilled_ref is not None else []
            with self._lock:
                if self.best_candidate is None and self.best_verification is None:
                    self.best_candidate = inline_cand

            self.update_node(
                task.id,
                status="done",
                summary=action.summary or f"Proposed candidate from {task.id}",
                artifact_refs=art_refs,
            )
            self.emit("task_completed", task_id=task.id, payload={"kind": node_kind})

            verify_id = f"verify_{self.next_num()}"
            self.upsert_node(
                LogicalTaskNode(
                    id=verify_id,
                    title=f"Verify candidate ({task.id})",
                    instructions="Run deterministic verifier on proposed candidate.",
                    kind="verify",
                    status="pending",
                    depends_on=[task.id],
                ),
                emit_added=True,
            )
            return Spawn(
                tasks=[],
                then=TaskSpec(
                    id=verify_id,
                    state="verify",
                    input={
                        "candidate": inline_cand,
                        "raw_ref_id": spilled_ref.ref_id if spilled_ref is not None else None,
                        "source_task_id": task.id,
                    },
                ),
                graph_edits=local_edits,
            )

        @machine.state("verify", deterministic=True)
        def verify_state(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Transition:
            _ = deps
            self.upsert_node(
                LogicalTaskNode(
                    id=task.id,
                    title="Verify candidate",
                    instructions="Run deterministic verifier on candidate.",
                    kind="verify",
                    status="running",
                    depends_on=list(task.depends_on),
                ),
                emit_added=True,
            )
            self.emit("task_started", task_id=task.id, payload={"role": "verifier"})

            inline_cand = task.input.get("candidate")
            raw_ref_id = task.input.get("raw_ref_id")
            ver_input: Any = inline_cand
            if isinstance(raw_ref_id, str):
                ref_obj = ctx.store.get_ref(raw_ref_id)
                if ref_obj is not None:
                    ver_input = ref_obj

            vr = self.verifier.verify(
                ver_input,
                VerifyContext(store=ctx.store, run_dir=self.run_path, problem=self.spec),
            )
            with self._lock:
                self.stats.verifications_run += 1
                if self.best_verification is None or (
                    vr.score is not None
                    and (self.best_verification.score is None or vr.score > self.best_verification.score)
                ):
                    self.best_candidate = inline_cand
                    self.best_verification = vr

                if vr.passed and self.verified_result is None:
                    self.verified_solution = inline_cand
                    self.verified_result = vr

            art_refs = [a.ref_id for a in vr.artifacts]
            self.update_node(
                task.id,
                status="done",
                summary=f"passed={vr.passed} score={vr.score}",
                artifact_refs=art_refs,
            )
            self.emit(
                "candidate_verified",
                task_id=task.id,
                payload={"passed": vr.passed, "score": vr.score},
            )
            self.emit("task_completed", task_id=task.id, payload={"kind": "verify"})

            prune_edits: list[GraphEdit] = []
            if vr.passed:
                ancestors: set[str] = set()
                cur: str | None = task.id
                while cur is not None:
                    ancestors.add(cur)
                    snap = ctx.graph.get(cur)
                    cur = snap.parent_id if snap is not None else None

                for snap in ctx.graph.tasks():
                    if snap.id in ancestors or snap.parent_id is None:
                        continue
                    if snap.state in ("execute_task", "ask_user") and snap.status in (
                        "pending",
                        "running",
                        "waiting",
                        "suspended",
                    ):
                        prune_edits.append(PruneBranch(task_id=snap.id, reason="solution_verified"))
                        self.update_node(snap.id, status="cancelled", summary="Pruned after verification")
                        self.emit(
                            "branch_pruned",
                            task_id=snap.id,
                            payload={"reason": "solution_verified"},
                        )

            return Done(
                output={
                    "verified": vr.passed,
                    "candidate": inline_cand,
                    "verification": vr.model_dump(),
                },
                artifacts=list(vr.artifacts),
                graph_edits=prune_edits,
            )

        @machine.state("replan")
        def replan_state(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Transition:
            if self.verified_result is not None:
                return Done(
                    output={
                        "verified": True,
                        "candidate": self.verified_solution,
                        "verification": self.verified_result.model_dump(),
                    }
                )

            wave = int(task.input.get("wave", 1))
            guidance = task.input.get("guidance")
            if wave > solver.config.max_replans or (
                self.cancel_token is not None and self.cancel_token.is_cancelled
            ):
                return Done(output={"verified": False, "stopped": True})

            self.upsert_node(
                LogicalTaskNode(
                    id=task.id,
                    title=f"Replan #{self.stats.replans + 1}",
                    instructions=str(guidance or "Evaluate branch outcomes and adapt graph."),
                    kind="replan",
                    status="running",
                    depends_on=list(task.depends_on),
                ),
                emit_added=True,
            )
            self.emit("task_started", task_id=task.id, payload={"role": "planner"})
            with self._lock:
                self.stats.replans += 1
            self.emit(
                "replan_triggered",
                task_id=task.id,
                payload={"wave": wave, "guidance": guidance},
            )

            dep_outcomes: dict[str, DepOutcome] = {
                k: v
                if isinstance(v, DepOutcome)
                else DepOutcome(task_id=k, status="done", output=v)
                for k, v in deps.items()
            }
            note_hits = self.notes.search(str(guidance or self.spec.goal), limit=5)

            decision, call_usage = run_replan_step(
                solver.planner_llm,
                spec=self.spec,
                graph_view=ctx.graph,
                dep_outcomes=dep_outcomes,
                note_hits=note_hits,
                best_verification=self.best_verification,
                guidance=str(guidance) if guidance is not None else None,
                tools=solver.tools,
                max_prompt_chars=max_prompt_chars,
            )
            ctx.record_usage(
                prompt_tokens=call_usage.prompt_tokens,
                completion_tokens=call_usage.completion_tokens,
                total_tokens=call_usage.total_tokens,
                llm_calls=call_usage.llm_calls,
                cost_usd=call_usage.cost_usd,
            )
            self.add_role_usage("planner", call_usage)

            if decision.note is not None:
                self.publish_note(decision.note, task_id=task.id)

            ancestors: set[str] = set()
            cur: str | None = task.id
            while cur is not None:
                ancestors.add(cur)
                s = ctx.graph.get(cur)
                cur = s.parent_id if s is not None else None

            prune_edits: list[GraphEdit] = []
            for pid in decision.prune_task_ids:
                snap = ctx.graph.get(pid)
                if (
                    snap is not None
                    and snap.id not in ancestors
                    and snap.parent_id is not None
                    and snap.status in ("pending", "running", "waiting", "suspended")
                ):
                    prune_edits.append(PruneBranch(task_id=pid, reason="pruned_by_replanner"))
                    self.update_node(pid, status="cancelled", summary="Pruned by replanner")
                    with self._lock:
                        for req_id, req in list(self.pending_inputs.items()):
                            if req.task_id == pid:
                                self.pending_inputs.pop(req_id, None)
                    self.emit("branch_pruned", task_id=pid, payload={"reason": "pruned_by_replanner"})

            if guidance and decision.action == "stop" and not decision.tasks and decision.candidate is None:
                decision.action = "spawn_wave"
                decision.tasks = [
                    PlannedTask(
                        id=f"work_resume_{self.next_num()}",
                        title="Follow-up worker step",
                        instructions=f"{self.spec.goal}\nGuidance: {guidance}",
                        kind="work",
                    )
                ]

            if decision.action == "propose":
                inline_cand, spilled_ref = ctx.store.maybe_spill(
                    decision.candidate,
                    self.budget.max_inline_bytes,
                )
                verify_id = f"verify_{self.next_num()}"
                self.upsert_node(
                    LogicalTaskNode(
                        id=verify_id,
                        title="Verify replanned candidate",
                        instructions="Verify candidate synthesized by replanner.",
                        kind="verify",
                        status="pending",
                        depends_on=[task.id],
                    ),
                    emit_added=True,
                )
                self.update_node(task.id, status="done", summary=decision.summary or "Proposed candidate")
                self.emit("task_completed", task_id=task.id, payload={"kind": "replan"})
                return Spawn(
                    tasks=[],
                    then=TaskSpec(
                        id=verify_id,
                        state="verify",
                        input={
                            "candidate": inline_cand,
                            "raw_ref_id": spilled_ref.ref_id if spilled_ref is not None else None,
                            "source_task_id": task.id,
                        },
                    ),
                    graph_edits=prune_edits,
                )

            if decision.action == "spawn_wave" and decision.tasks:
                existing = set(ctx.graph)
                prefix = (
                    ""
                    if not any(t.id in existing for t in decision.tasks)
                    else f"w{wave + 1}_{self.next_num()}_"
                )
                next_specs = compile_plan_to_tasks(
                    PlanDecision(summary=decision.summary, tasks=decision.tasks),
                    wave_prefix=prefix,
                    existing_ids=existing,
                )
                next_replan_id = f"replan_{self.next_num()}"
                while next_replan_id in existing or any(s.id == next_replan_id for s in next_specs):
                    next_replan_id = f"replan_{self.next_num()}"

                for ns in next_specs:
                    kind: LogicalTaskKind = "user_input" if ns.state == "ask_user" else (
                        "combine" if ns.metadata.get("kind") == "combine" else "work"
                    )
                    self.upsert_node(
                        LogicalTaskNode(
                            id=ns.id or f"task_{self.next_num()}",
                            title=str(ns.metadata.get("title") or ns.id),
                            instructions=str(ns.metadata.get("instructions") or self.spec.goal),
                            kind=kind,
                            status="pending",
                            depends_on=list(ns.depends_on),
                        ),
                        emit_added=True,
                    )

                self.update_node(task.id, status="done", summary=decision.summary or f"Spawned wave {wave + 1}")
                self.emit("task_completed", task_id=task.id, payload={"kind": "replan"})
                return Spawn(
                    tasks=next_specs,
                    then=TaskSpec(
                        id=next_replan_id,
                        state="replan",
                        on_dep_failure="deliver",
                        input={"wave": wave + 1},
                        metadata={"kind": "replan"},
                    ),
                    graph_edits=prune_edits,
                )

            if decision.action == "ask_user":
                draft = decision.input_request
                ask_id = f"ask_{self.next_num()}"
                req_dict = (
                    draft.model_dump()
                    if draft is not None
                    else {
                        "request_id": f"req_{ask_id}",
                        "prompt": decision.summary or "Clarification required",
                        "kind": "text",
                        "required": True,
                    }
                )
                next_replan_id = f"replan_{self.next_num()}"
                ask_spec = TaskSpec(
                    id=ask_id,
                    state="ask_user",
                    input={"request": req_dict, "title": f"User input ({ask_id})", "instructions": req_dict["prompt"]},
                )
                self.upsert_node(
                    LogicalTaskNode(
                        id=ask_id,
                        title=f"User input ({ask_id})",
                        instructions=str(req_dict["prompt"]),
                        kind="user_input",
                        status="pending",
                        depends_on=[task.id],
                    ),
                    emit_added=True,
                )
                self.update_node(task.id, status="done", summary="Requested user clarification")
                self.emit("task_completed", task_id=task.id, payload={"kind": "replan"})
                return Spawn(
                    tasks=[ask_spec],
                    then=TaskSpec(
                        id=next_replan_id,
                        state="replan",
                        on_dep_failure="deliver",
                        input={"wave": wave + 1},
                    ),
                    graph_edits=prune_edits,
                )

            if decision.action == "fail":
                err_msg = decision.error or decision.summary or "Replanner reported unrecoverable failure."
                self.update_node(task.id, status="failed", error=err_msg)
                self.emit("task_failed", task_id=task.id, payload={"error": err_msg})
                return Fail(error=err_msg, retryable=False, graph_edits=prune_edits)

            self.update_node(task.id, status="done", summary=decision.summary or "Stopped replanning.")
            self.emit("task_completed", task_id=task.id, payload={"kind": "replan"})
            return Done(
                output={"verified": False, "summary": decision.summary},
                graph_edits=prune_edits,
            )

        return machine


class Solver:
    """High-level L2 dynamic reasoning solver facade compiled onto L1 StateMachine."""

    def __init__(
        self,
        *,
        planner_llm: LLMClient,
        worker_llm: LLMClient | None = None,
        tools: Sequence[Tool] = (),
        note_index: NoteIndex | None = None,
        config: SolverConfig | None = None,
    ) -> None:
        self.planner_llm = planner_llm
        self.worker_llm = worker_llm if worker_llm is not None else planner_llm
        self.tools = tuple(tools)
        self.note_index = note_index
        self.config = config if config is not None else SolverConfig()

    def validate(self, spec: ProblemSpec, verifier: Verifier) -> ValidationReport:
        """Synchronously validate ``spec``, registered ``tools``, and ``verifier``."""
        return validate_spec(spec, verifier, self.tools)

    def solve(
        self,
        spec: ProblemSpec,
        verifier: Verifier,
        *,
        run_dir: str | Path | None = None,
        on_event: Callable[[SolverEvent], None] | None = None,
        on_input_request: Callable[[InputRequest], Any] | None = None,
        cancel_token: CancelToken | None = None,
    ) -> SolveResult:
        """Validate inputs and solve ``spec`` using the L1-backed dynamic task graph."""
        if self.config.validate_before_run:
            report = self.validate(spec, verifier)
            if not report.ok:
                raise SpecValidationError(report)

        t0 = time.monotonic()
        run_id = f"run_{uuid.uuid4().hex[:12]}"
        run_path = Path(run_dir) if run_dir is not None else None
        run_dir_str = str(run_path) if run_path is not None else None

        store = ArtifactStore(run_path / "artifacts" if run_path is not None else None)
        notes = (
            self.note_index
            if self.note_index is not None
            else JsonlNoteIndex(run_path / "notes.jsonl" if run_path is not None else None)
        )
        writer = _BundleWriter(run_path, run_id, initial_seq=0)
        writer.reset_event_log()
        graph = LogicalGraphSnapshot(run_id=run_id, updated_at=_now_iso(), nodes={})
        stats = SolveStats()
        usage_by_role: dict[str, Usage] = {}
        budget = self.config.budget

        pre_reason = _budget_precheck_reason(budget, cancel_token)
        if pre_reason is not None:
            result = SolveResult(
                run_id=run_id,
                run_dir=run_dir_str,
                status="budget_exceeded",
                summary=pre_reason,
                usage=Usage(),
                usage_by_role={},
                stats=stats,
                wall_clock_ms=round((time.monotonic() - t0) * 1000.0, 2),
            )
            writer.emit(
                "finished",
                payload={"status": "budget_exceeded", "reason": pre_reason},
                on_event=on_event,
            )
            writer.persist_bundle(
                result=result,
                graph=graph,
                solver_meta=self._build_solver_meta(
                    run_id=run_id,
                    spec=spec,
                    verifier=verifier,
                    budget=budget,
                    result=result,
                    seq=writer.seq,
                    node_counter=0,
                    note_counter=0,
                    unrolled_notes=[],
                ),
            )
            return result

        runtime = _SolverRuntime(
            solver=self,
            run_id=run_id,
            run_path=run_path,
            spec=spec,
            verifier=verifier,
            budget=budget,
            store=store,
            notes=notes,
            writer=writer,
            graph=graph,
            stats=stats,
            usage_by_role=usage_by_role,
            on_event=on_event,
            on_input_request=on_input_request,
            cancel_token=cancel_token,
        )
        machine = runtime.build_machine()
        root_spec = TaskSpec(id="plan_1", state="plan", input={"wave": 1})

        l1_result = machine.run(
            root_spec,
            run_dir=run_path,
            max_concurrent=self.config.max_concurrent,
            budget=budget,
        )
        return self._finalize_run(
            runtime=runtime,
            l1_result=l1_result,
            run_dir_str=run_dir_str,
            t0=t0,
            prior_wall_ms=0.0,
            prior_usage=Usage(),
        )

    def resume(
        self,
        run_dir: str | Path,
        *,
        resume_inputs: dict[str, Any] | None = None,
        guidance: str | None = None,
        budget: RunBudget | None = None,
        verifier: Verifier | None = None,
        on_event: Callable[[SolverEvent], None] | None = None,
        on_input_request: Callable[[InputRequest], Any] | None = None,
        cancel_token: CancelToken | None = None,
    ) -> SolveResult:
        """Wake a suspended run or continue an unverified/budget_exceeded run."""
        t0 = time.monotonic()
        run_path = Path(run_dir)
        meta_path = run_path / ".solver_state.json"
        result_path = run_path / "result.json"
        graph_path = run_path / "graph.json"
        checkpoint = CheckpointStore(run_path)
        l1_snapshot = checkpoint.load_state()
        if not meta_path.exists() or not result_path.exists() or not graph_path.exists() or l1_snapshot is None:
            raise FileNotFoundError(f"Missing Solver checkpoint artifacts in {run_path}")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        prev_result = SolveResult.model_validate_json(result_path.read_text(encoding="utf-8"))
        graph = LogicalGraphSnapshot.model_validate_json(graph_path.read_text(encoding="utf-8"))
        spec = ProblemSpec.model_validate(meta["problem"])
        active_budget = budget if budget is not None else RunBudget.model_validate(meta["budget"])

        resolved_verifier = verifier
        if resolved_verifier is None:
            vmeta = meta.get("verifier_meta")
            if isinstance(vmeta, dict) and vmeta.get("kind") == "command":
                resolved_verifier = CommandVerifier(
                    vmeta["command"],
                    cwd=vmeta.get("cwd"),
                    timeout_s=float(vmeta.get("timeout_s", 60.0)),
                    result_mode=vmeta.get("result_mode", "exit_code_or_json"),
                )
            else:
                raise ValueError(
                    "verifier must be provided to Solver.resume() when the run did not use CommandVerifier"
                )

        if self.config.validate_before_run:
            report = self.validate(spec, resolved_verifier)
            if not report.ok:
                raise SpecValidationError(report)

        if prev_result.status == "verified":
            return prev_result

        store = ArtifactStore(run_path / "artifacts")
        notes = (
            self.note_index
            if self.note_index is not None
            else JsonlNoteIndex(run_path / "notes.jsonl")
        )
        writer = _BundleWriter(run_path, prev_result.run_id, initial_seq=int(meta.get("seq", 0)))
        stats = prev_result.stats.model_copy(deep=True)
        usage_by_role = {k: v.model_copy(deep=True) for k, v in prev_result.usage_by_role.items()}
        pending_map = {req.request_id: req for req in prev_result.pending_inputs}

        runtime = _SolverRuntime(
            solver=self,
            run_id=prev_result.run_id,
            run_path=run_path,
            spec=spec,
            verifier=resolved_verifier,
            budget=active_budget,
            store=store,
            notes=notes,
            writer=writer,
            graph=graph,
            stats=stats,
            usage_by_role=usage_by_role,
            on_event=on_event,
            on_input_request=on_input_request,
            cancel_token=cancel_token,
            best_candidate=prev_result.best_candidate,
            best_verification=prev_result.best_verification,
            pending_inputs=pending_map,
            node_counter=int(meta.get("node_counter", len(graph.nodes))),
            note_counter=int(meta.get("note_counter", 0)),
            unrolled_notes=list(meta.get("unrolled_notes", [])),
        )

        provided = dict(resume_inputs or {})
        l1_resume_inputs: dict[str, Any] = {}
        if prev_result.status == "suspended" and pending_map:
            for req_id, req in list(pending_map.items()):
                has_answer = req_id in provided or req.task_id in provided
                if has_answer:
                    val = provided[req_id] if req_id in provided else provided[req.task_id]
                elif on_input_request is not None:
                    val = on_input_request(req)
                    has_answer = True
                else:
                    val = None

                if has_answer:
                    l1_resume_inputs[req_id] = val
                    l1_resume_inputs[req.task_id] = val
                    pending_map.pop(req_id, None)
                    runtime.pending_inputs.pop(req_id, None)
                    runtime.emit(
                        "input_received",
                        task_id=req.task_id,
                        payload={"request_id": req_id, "value": val},
                    )
                    l1_task = l1_snapshot.get("tasks", {}).get(req.task_id, {})
                    if l1_task.get("complete_on_resume"):
                        runtime.update_node(req.task_id, status="done", summary=f"Answered {req_id}")
                        runtime.emit("task_completed", task_id=req.task_id, payload={"kind": "user_input"})

            if any(req.required for req in runtime.pending_inputs.values()):
                suspended = SolveResult(
                    run_id=prev_result.run_id,
                    run_dir=str(run_path),
                    status="suspended",
                    best_candidate=runtime.best_candidate,
                    best_verification=runtime.best_verification,
                    pending_inputs=list(runtime.pending_inputs.values()),
                    summary="Awaiting required user input.",
                    usage=prev_result.usage,
                    usage_by_role=runtime.usage_by_role,
                    stats=runtime.stats,
                    wall_clock_ms=round(
                        prev_result.wall_clock_ms + (time.monotonic() - t0) * 1000.0, 2
                    ),
                )
                runtime.emit("finished", payload={"status": "suspended"})
                writer.persist_bundle(
                    result=suspended,
                    graph=runtime.graph,
                    solver_meta=self._build_solver_meta(
                        run_id=prev_result.run_id,
                        spec=spec,
                        verifier=resolved_verifier,
                        budget=active_budget,
                        result=suspended,
                        seq=writer.seq,
                        node_counter=runtime._node_counter,
                        note_counter=runtime._note_counter,
                        unrolled_notes=runtime._unrolled_notes,
                    ),
                )
                return suspended

        if prev_result.status in ("unverified", "budget_exceeded", "failed") or guidance is not None:
            l1_tasks = l1_snapshot.get("tasks", {})
            has_pending = any(
                t.get("status") in ("pending", "waiting", "suspended", "running")
                for t in l1_tasks.values()
            )
            has_woken_or_ready = bool(l1_resume_inputs) or any(
                t.get("status") == "pending"
                and all(
                    l1_tasks.get(d, {}).get("status")
                    in (("done", "failed", "cancelled") if t.get("on_dep_failure") == "deliver" else ("done",))
                    for d in t.get("depends_on", [])
                )
                for t in l1_tasks.values()
            )
            if has_pending and has_woken_or_ready and guidance is not None:
                for tid, tdata in l1_tasks.items():
                    if tdata.get("state") == "replan" and tdata.get("status") == "pending":
                        tdata.setdefault("input", {})["guidance"] = guidance
                        break
                checkpoint.save_state(l1_snapshot)
            elif (
                not has_pending
                or not has_woken_or_ready
                or l1_tasks.get(l1_snapshot["root_task_id"], {}).get("status")
                in ("done", "failed", "cancelled")
            ):
                replan_id = f"replan_resume_{runtime.next_num()}"
                root_id = str(l1_snapshot["root_task_id"])
                prior_done_ids = [
                    tid for tid, td in l1_tasks.items() if td.get("status") in ("done", "failed", "cancelled")
                ]
                replan_task = Task(
                    id=replan_id,
                    state="replan",
                    depends_on=prior_done_ids[-1:] if prior_done_ids else [],
                    parent_id=root_id,
                    depth=1,
                    status="pending",
                    on_dep_failure="deliver",
                    input={
                        "wave": runtime.stats.replans + 1,
                        "guidance": guidance,
                    },
                )
                l1_tasks[replan_id] = replan_task.model_dump()
                root_dict = l1_tasks[root_id]
                root_dict["status"] = "waiting"
                root_dict["continuation_id"] = replan_id
                root_dict["output"] = None
                checkpoint.save_state(l1_snapshot)

        machine = runtime.build_machine()
        l1_result = machine.resume(
            run_path,
            resume_inputs=l1_resume_inputs or None,
            max_concurrent=self.config.max_concurrent,
            budget=active_budget,
        )
        return self._finalize_run(
            runtime=runtime,
            l1_result=l1_result,
            run_dir_str=str(run_path),
            t0=t0,
            prior_wall_ms=prev_result.wall_clock_ms,
            prior_usage=Usage(),
        )

    def _finalize_run(
        self,
        *,
        runtime: _SolverRuntime,
        l1_result: RunResult,
        run_dir_str: str | None,
        t0: float,
        prior_wall_ms: float,
        prior_usage: Usage,
    ) -> SolveResult:
        runtime.sync_graph_statuses_from_l1(l1_result.tasks)
        total_usage = prior_usage.add(l1_result.usage)

        status: SolveStatus
        solution: Any = None
        verification: VerificationResult | None = None
        summary = ""

        if runtime.verified_result is not None and runtime.verified_result.passed:
            status = "verified"
            solution = runtime.verified_solution
            verification = runtime.verified_result
            summary = "Verified candidate solution found."
        elif l1_result.status == "budget_exceeded" or (
            runtime.cancel_token is not None and runtime.cancel_token.is_cancelled
        ):
            status = "budget_exceeded"
            summary = (
                runtime.cancel_token.reason
                if runtime.cancel_token is not None and runtime.cancel_token.is_cancelled and runtime.cancel_token.reason
                else "Execution stopped due to RunBudget limit."
            )
        elif l1_result.status == "suspended" or runtime.pending_inputs:
            status = "suspended"
            summary = "Suspended awaiting required user input."
        elif runtime.stats.verifications_run > 0 or runtime.best_candidate is not None:
            status = "unverified"
            verification = runtime.best_verification
            summary = "Candidate did not pass deterministic verification."
        elif l1_result.status == "failed" or l1_result.failed_task_ids:
            status = "failed"
            first_err = next(
                (l1_result.tasks[tid].error for tid in l1_result.failed_task_ids if l1_result.tasks[tid].error),
                "Task execution failed.",
            )
            summary = str(first_err)
        else:
            status = "unverified"
            summary = "Solver finished without producing a verified solution."

        wall_ms = round(prior_wall_ms + (time.monotonic() - t0) * 1000.0, 2)
        result = SolveResult(
            run_id=runtime.run_id,
            run_dir=run_dir_str,
            status=status,
            solution=solution,
            verification=verification,
            best_candidate=runtime.best_candidate,
            best_verification=runtime.best_verification,
            pending_inputs=list(runtime.pending_inputs.values()),
            summary=summary,
            usage=total_usage,
            usage_by_role=runtime.usage_by_role,
            stats=runtime.stats,
            wall_clock_ms=wall_ms,
        )
        runtime.emit("finished", payload={"status": status, "summary": summary})
        runtime.writer.persist_bundle(
            result=result,
            graph=runtime.graph,
            solver_meta=self._build_solver_meta(
                run_id=runtime.run_id,
                spec=runtime.spec,
                verifier=runtime.verifier,
                budget=runtime.budget,
                result=result,
                seq=runtime.writer.seq,
                node_counter=runtime._node_counter,
                note_counter=runtime._note_counter,
                unrolled_notes=runtime._unrolled_notes,
            ),
        )
        return result

    @staticmethod
    def _build_solver_meta(
        *,
        run_id: str,
        spec: ProblemSpec,
        verifier: Verifier,
        budget: RunBudget,
        result: SolveResult,
        seq: int,
        node_counter: int,
        note_counter: int,
        unrolled_notes: list[str],
    ) -> dict[str, Any]:
        verifier_meta = (
            verifier.to_metadata()
            if isinstance(verifier, CommandVerifier)
            else {"kind": "callable"}
        )
        return {
            "schema_version": "1.0",
            "run_id": run_id,
            "problem": spec.model_dump(),
            "budget": budget.model_dump(),
            "verifier_meta": verifier_meta,
            "seq": seq,
            "node_counter": node_counter,
            "note_counter": note_counter,
            "unrolled_notes": unrolled_notes,
            "status": result.status,
        }
