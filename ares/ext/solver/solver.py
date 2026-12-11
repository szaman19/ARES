"""L2 Dynamic Solver compiled onto L1 StateMachine (`plan -> execute_task / ask_user / verify -> replan`)."""

from __future__ import annotations

import hashlib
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
from ares.ext.solver.proc_tools import build_proc_tools
from ares.ext.solver.protocol import (
    DEFAULT_MAX_PROMPT_CHARS,
    NoteDraft,
    PlanDecision,
    PlannedTask,
    RunOutcomeEntry,
    TaskDirective,
    TaskMessage,
    TaskMessageDraft,
    canonical_candidate_key,
    compile_plan_to_tasks,
    run_plan_step,
    run_replan_step,
    run_worker_tool_loop,
    summarize_tool_trace,
    validate_worker_scope,
)
from ares.ext.solver.validation import validate as validate_spec
from ares.ext.solver.verifier import CommandVerifier, Verifier, VerifyContext
from ares.ext.tools.base import Tool, ToolContext, ToolResult
from ares.ext.tools.synthesized import RegisterToolMetaTool, ToolRegistry
from ares.machine import StateMachine, TaskContext
from ares.store import ArtifactStore, CheckpointStore, ProcStore, _atomic_write_bytes
from ares.types import (
    AddDep,
    AddTask,
    ArtifactRef,
    DepOutcome,
    Done,
    Fail,
    GraphEdit,
    GraphView,
    PruneBranch,
    RemoveDep,
    RunBudget,
    RunResult,
    Spawn,
    Suspend,
    Task,
    TaskSpec,
    Transition,
    UpdateTask,
    Usage,
)

_AUTO_ROLLUP_THRESHOLD = 20


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _budget_precheck_reason(budget: RunBudget, cancel_token: CancelToken | None) -> str | None:
    if cancel_token is not None and cancel_token.is_cancelled:
        return cancel_token.reason or "cancelled_by_caller"
    if budget.max_tasks is not None and budget.max_tasks <= 0:
        return f"Budget exhausted: max_tasks={budget.max_tasks}"
    if budget.max_tokens is not None and budget.max_tokens <= 0:
        return f"Budget exhausted: max_tokens={budget.max_tokens}"
    if budget.max_cost_usd is not None and budget.max_cost_usd <= 0:
        return f"Budget exhausted: max_cost_usd={budget.max_cost_usd}"
    if budget.max_wall_clock_s is not None and budget.max_wall_clock_s <= 0:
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


class _ToolCache:
    """Thread-safe single-flight memoization cache for opt-in read-only tools (``cacheable=True``)."""

    def __init__(
        self,
        store: ArtifactStore,
        initial_entries: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self._store = store
        self._lock = threading.Lock()
        self._entries: dict[str, dict[str, Any]] = dict(initial_entries or {})
        self._in_flight: dict[str, threading.Event] = {}

    @staticmethod
    def _make_key(tool_name: str, args: dict[str, Any], cache_version: str | None = None) -> str:
        serialized = json.dumps(args, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
        digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
        if cache_version:
            return f"{tool_name}@{cache_version}:{digest}"
        return f"{tool_name}:{digest}"

    def _serialize(self, res: ToolResult) -> dict[str, Any]:
        output_val, _ = self._store.maybe_spill(res.output, 16384)
        return {
            "output": output_val,
            "artifacts": [a.model_dump() for a in res.artifacts],
        }

    def _deserialize(self, entry: dict[str, Any]) -> ToolResult:
        raw_out = entry.get("output")
        if ArtifactStore.is_artifact_handle(raw_out):
            ref_id = ArtifactStore.extract_ref_id(raw_out)
            if ref_id is not None:
                try:
                    raw_out = json.loads(self._store.get_text(ref_id))
                except Exception:  # noqa: BLE001
                    try:
                        raw_out = self._store.get_text(ref_id)
                    except Exception:  # noqa: BLE001
                        pass
        artifacts = [ArtifactRef.model_validate(a) for a in entry.get("artifacts", [])]
        return ToolResult(ok=True, output=raw_out, artifacts=artifacts)

    def execute_cached(
        self,
        tool: Tool,
        args: dict[str, Any],
        ctx: ToolContext,
    ) -> tuple[ToolResult, bool]:
        cache_ver = getattr(tool, "cache_version", None)
        key = self._make_key(tool.name, args, cache_version=str(cache_ver) if cache_ver else None)
        while True:
            wait_ev: threading.Event | None = None
            with self._lock:
                entry = self._entries.get(key)
                if entry is not None:
                    return self._deserialize(entry), True
                wait_ev = self._in_flight.get(key)
                if wait_ev is None:
                    own_ev = threading.Event()
                    self._in_flight[key] = own_ev
                    break
            wait_ev.wait()

        res: ToolResult | None = None
        try:
            res = tool.execute(args, ctx)
            return res, False
        except Exception as exc:  # noqa: BLE001
            err_res = ToolResult(ok=False, error=f"Tool {tool.name!r} raised {type(exc).__name__}: {exc}")
            res = err_res
            return err_res, False
        finally:
            with self._lock:
                if res is not None and res.ok:
                    self._entries[key] = self._serialize(res)
                self._in_flight.pop(key, None)
                own_ev.set()

    def export_entries(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {k: dict(v) for k, v in self._entries.items()}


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
        run_outcomes: list[RunOutcomeEntry] | None = None,
        replanner_inbox: list[TaskMessage] | None = None,
        task_directives: dict[str, list[str]] | None = None,
        tested_candidate_keys: Sequence[str] | None = None,
        tool_cache_entries: dict[str, dict[str, Any]] | None = None,
        synthesized_tools: Sequence[dict[str, Any]] | None = None,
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
        self.run_outcomes: list[RunOutcomeEntry] = list(run_outcomes or [])
        self.verified_outcomes_by_key: dict[str, RunOutcomeEntry] = {
            e.candidate_key: e
            for e in self.run_outcomes
            if e.candidate_key is not None and e.kind in ("verified_pass", "verified_fail")
        }
        self.tested_candidate_keys: set[str] = set(tested_candidate_keys or ()) | set(
            self.verified_outcomes_by_key.keys()
        )
        self.in_flight_candidate_keys: dict[str, str] = {}
        self.replanner_inbox: list[TaskMessage] = list(replanner_inbox or [])
        self.parent_inboxes: dict[str, list[TaskMessage]] = {}
        self.task_directives: dict[str, list[str]] = {
            k: list(v) for k, v in (task_directives or {}).items()
        }
        self.tool_cache = _ToolCache(store, initial_entries=tool_cache_entries)
        allowed_read_roots = [
            Path(ds.uri)
            for ds in spec.data_sources
            if ds.kind in ("file", "dir") and ds.uri
        ]
        self.tool_registry = ToolRegistry(
            solver.tools,
            allowed_read_roots=allowed_read_roots,
            max_synthesized=solver.config.max_synthesized_tools,
            default_timeout_s=solver.config.synthesized_tool_timeout_s,
        )
        if synthesized_tools:
            self.tool_registry.load_specs(
                synthesized_tools,
                store=store,
                run_dir=run_path,
            )
        self._msg_counter: int = len(self.replanner_inbox)
        self._outcome_counter: int = len(self.run_outcomes)
        self._active_interrupt_id: str | None = None
        self._wave_counter: int = max(1, stats.replans + 1)
        self._start_monotonic: float = time.monotonic()
        self._lock = threading.Lock()

    def next_num(self) -> int:
        with self._lock:
            self._node_counter += 1
            return self._node_counter

    def alloc_unique_id(self, prefix: str, ctx: TaskContext | None = None) -> str:
        existing = set(ctx.graph) if ctx is not None else set()
        while True:
            cand = f"{prefix}_{self.next_num()}"
            if cand not in existing and cand not in self.graph.nodes:
                return cand

    def resolve_candidate_key(self, candidate: Any) -> str:
        fn = getattr(self.solver, "candidate_key_fn", None)
        if fn is not None:
            try:
                custom = fn(candidate)
                if isinstance(custom, str) and custom.strip():
                    return custom.strip()
            except Exception:  # noqa: BLE001
                pass
        return canonical_candidate_key(candidate)

    def get_tested_candidate_keys(self) -> list[str]:
        with self._lock:
            return sorted(self.tested_candidate_keys)

    def execute_tool(
        self,
        tool_map: dict[str, Tool],
        tool_name: str,
        tool_args: dict[str, Any],
        tool_ctx: ToolContext,
    ) -> tuple[ToolResult, bool]:
        tool = tool_map.get(tool_name)
        if tool is None:
            return (
                ToolResult(
                    ok=False,
                    error=f"Unknown tool {tool_name!r}; available: {sorted(tool_map.keys())}",
                ),
                False,
            )
        if self.solver.config.enable_tool_cache and bool(getattr(tool, "cacheable", False)):
            return self.tool_cache.execute_cached(tool, tool_args, tool_ctx)
        try:
            return tool.execute(tool_args, tool_ctx), False
        except Exception as exc:  # noqa: BLE001
            return (
                ToolResult(ok=False, error=f"Tool {tool_name!r} raised {type(exc).__name__}: {exc}"),
                False,
            )

    def save_checkpoint_state(self) -> None:
        if self.run_path is None:
            return
        with self._lock:
            snap_stats = self.stats.model_copy(deep=True)
            snap_usage_by_role = {k: v.model_copy(deep=True) for k, v in self.usage_by_role.items()}
            total_usage = Usage()
            for role_u in snap_usage_by_role.values():
                total_usage = total_usage.add(role_u)
            if self.verified_result is not None and self.verified_result.passed:
                status: SolveStatus = "verified"
                solution = self.verified_solution
                verification = self.verified_result
                summary = "Verified candidate solution found."
            else:
                status = "suspended" if self.pending_inputs else "unverified"
                solution = None
                verification = self.best_verification
                summary = "Execution in progress (checkpointed)."
            result_snap = SolveResult(
                run_id=self.run_id,
                run_dir=str(self.run_path),
                status=status,
                solution=solution,
                verification=verification,
                best_candidate=self.best_candidate,
                best_verification=self.best_verification,
                pending_inputs=list(self.pending_inputs.values()),
                summary=summary,
                usage=total_usage,
                usage_by_role=snap_usage_by_role,
                stats=snap_stats,
                wall_clock_ms=round((time.monotonic() - self._start_monotonic) * 1000.0, 2),
            )
            graph_copy = self.graph.model_copy(deep=True)
            solver_meta = self.solver._build_solver_meta(
                run_id=self.run_id,
                spec=self.spec,
                verifier=self.verifier,
                budget=self.budget,
                result=result_snap,
                seq=self.writer.seq,
                node_counter=self._node_counter,
                note_counter=self._note_counter,
                unrolled_notes=list(self._unrolled_notes),
                run_outcomes=[e.model_dump() for e in self.run_outcomes[-200:]],
                replanner_inbox=[m.model_dump() for m in self.replanner_inbox[-20:]],
                task_directives=dict(self.task_directives),
                tested_candidate_keys=sorted(self.tested_candidate_keys),
                tool_cache=self.tool_cache.export_entries(),
                synthesized_tools=self.tool_registry.export_specs(),
                verified_solution=self.verified_solution,
                verified_result=self.verified_result,
            )
        self.writer.persist_bundle(result=result_snap, graph=graph_copy, solver_meta=solver_meta)

    def record_outcome(
        self,
        *,
        task_id: str,
        kind: str,
        candidate: Any = None,
        score: float | None = None,
        diagnostics: str = "",
        worker_summary: str | None = None,
    ) -> RunOutcomeEntry:
        ckey = self.resolve_candidate_key(candidate) if candidate is not None else None
        cprev: str | None = None
        if candidate is not None:
            raw_prev = (
                candidate
                if isinstance(candidate, str)
                else json.dumps(candidate, ensure_ascii=False, sort_keys=True, default=str)
            )
            cprev = raw_prev[:160] + ("..." if len(raw_prev) > 160 else "")
        with self._lock:
            self._outcome_counter += 1
            entry = RunOutcomeEntry(
                entry_id=f"out_{self._outcome_counter}",
                task_id=task_id,
                wave=self._wave_counter,
                kind=kind,  # type: ignore[arg-type]
                candidate_key=ckey,
                candidate_preview=cprev,
                score=score,
                diagnostics=diagnostics,
                worker_summary=worker_summary,
            )
            self.run_outcomes.append(entry)
            if ckey is not None and kind in ("verified_pass", "verified_fail"):
                self.tested_candidate_keys.add(ckey)
                prev = self.verified_outcomes_by_key.get(ckey)
                if prev is None or ((score or -1e9) > (prev.score or -1e9)):
                    self.verified_outcomes_by_key[ckey] = entry
            return entry

    def claim_in_flight_candidate(self, candidate: Any, task_id: str) -> str:
        ckey = self.resolve_candidate_key(candidate)
        with self._lock:
            self.in_flight_candidate_keys[ckey] = task_id
        return ckey

    def release_in_flight_candidate(self, candidate: Any) -> None:
        ckey = self.resolve_candidate_key(candidate)
        with self._lock:
            self.in_flight_candidate_keys.pop(ckey, None)

    def check_duplicate_candidate(self, candidate: Any, task_id: str) -> str | None:
        ckey = self.resolve_candidate_key(candidate)
        with self._lock:
            prev = self.verified_outcomes_by_key.get(ckey)
            if prev is not None:
                return (
                    f"Duplicate candidate ({prev.candidate_preview}): already verified as "
                    f"{prev.kind} (score={prev.score}, diagnostics={prev.diagnostics[:180]!r})."
                )
            if ckey in self.tested_candidate_keys:
                return f"Duplicate candidate ({ckey}): already verified in an earlier wave."
            holder = self.in_flight_candidate_keys.get(ckey)
            if holder is not None and holder != task_id:
                return f"Candidate is already being verified in-flight by sibling task {holder!r}."
        return None

    def contrastive_views(self, best_k: int, fail_k: int) -> tuple[list[RunOutcomeEntry], list[RunOutcomeEntry]]:
        with self._lock:
            verified = [e for e in self.verified_outcomes_by_key.values() if e.kind in ("verified_pass", "verified_fail")]
            # Deduplicate failure entries while preserving most recent / informative diagnostics
            all_fails = [
                e
                for e in self.run_outcomes
                if e.kind in ("verified_fail", "task_fail", "escalation")
            ]
        verified_sorted = sorted(
            verified,
            key=lambda e: (1 if e.kind == "verified_pass" else 0, float(e.score) if e.score is not None else -1e9),
            reverse=True,
        )
        best_slice = verified_sorted[: max(0, best_k)]
        best_ids = {e.entry_id for e in best_slice}

        fail_slice: list[RunOutcomeEntry] = []
        seen_keys: set[str] = set()
        for e in reversed(all_fails):
            if e.entry_id in best_ids and len(verified_sorted) <= best_k:
                # Still allow low-scoring verified fails to appear in FailingRuns so replanner contrasts them
                pass
            dedup = e.candidate_key or f"{e.kind}:{e.diagnostics[:100]}"
            if dedup in seen_keys:
                continue
            seen_keys.add(dedup)
            fail_slice.append(e)
            if len(fail_slice) >= max(0, fail_k):
                break
        return best_slice, fail_slice

    def post_message(
        self,
        *,
        from_task_id: str,
        draft: TaskMessageDraft,
        parent_id: str | None = None,
    ) -> TaskMessage:
        with self._lock:
            self._msg_counter += 1
            msg = TaskMessage(
                msg_id=f"msg_{self._msg_counter}",
                from_task_id=from_task_id,
                wave=self._wave_counter,
                to=draft.to,
                kind=draft.kind,
                summary=draft.summary,
                suggested_prune_ids=list(draft.suggested_prune_ids),
                artifact_refs=list(draft.artifact_refs),
            )
            self.replanner_inbox.append(msg)
            if parent_id and (draft.to == "parent" or draft.kind == "child_report"):
                self.parent_inboxes.setdefault(parent_id, []).append(msg)
            return msg

    def drain_replanner_inbox(self, limit: int = 8) -> list[TaskMessage]:
        with self._lock:
            if limit <= 0:
                return []
            msgs = list(self.replanner_inbox[-limit:])
            self.replanner_inbox.clear()
            return msgs

    def pop_parent_messages(self, task_id: str, limit: int = 6) -> list[TaskMessage]:
        with self._lock:
            msgs = list(self.parent_inboxes.pop(task_id, []))
            return msgs[-limit:]

    def add_directive(self, task_id: str, directive_text: str) -> None:
        text = directive_text.strip()
        if not text:
            return
        with self._lock:
            cur = self.task_directives.setdefault(task_id, [])
            if text not in cur:
                cur.append(text)

    def pop_directives(self, task_id: str) -> list[str]:
        with self._lock:
            return list(self.task_directives.pop(task_id, []))

    def maybe_build_interrupt_edit(
        self,
        ctx: TaskContext,
        *,
        trigger: str,
        source_task_id: str,
    ) -> list[GraphEdit]:
        """Coalesce mid-wave failure/escalation into an OS-like preempting replan interrupt."""
        if not getattr(self.solver.config, "event_driven_replan", True):
            return []
        if self.verified_result is not None or (
            self.cancel_token is not None and self.cancel_token.is_cancelled
        ):
            return []
        if self.solver.config.max_replans is not None and self.stats.replans >= self.solver.config.max_replans:
            return []

        with self._lock:
            if self._active_interrupt_id is not None:
                irq_snap = ctx.graph.get(self._active_interrupt_id)
                # Coalesce both active interrupts in graph AND same-wave interrupts not yet committed to ctx.graph
                if irq_snap is None or irq_snap.status in ("pending", "running", "waiting"):
                    return []
                self._active_interrupt_id = None

            # Mutual exclusion: do not fire an interrupt if a replan is running OR a pending wave replan is about to run
            all_tasks = ctx.graph.tasks()
            if any(s.state == "replan" and s.status == "running" for s in all_tasks):
                return []

            terminal_statuses = ("done", "failed", "cancelled")
            finishing_ids = {ctx.task_id, source_task_id}
            pending_replans = [
                s for s in all_tasks if s.state == "replan" and s.status == "pending"
            ]
            for rp in pending_replans:
                if all(
                    (dep in finishing_ids)
                    or (
                        (dep_snap := ctx.graph.get(dep)) is not None
                        and dep_snap.status in terminal_statuses
                    )
                    for dep in rp.depends_on
                ):
                    return []

            pending_siblings = [
                s
                for s in all_tasks
                if s.id not in finishing_ids
                and s.state in ("execute_task", "ask_user")
                and s.status == "pending"
            ]
            # If zero pending siblings remain, normal wave-end replan continuation runs next automatically
            if not pending_siblings:
                return []

            if self.budget.max_tasks is not None and len(ctx.graph) + 1 > self.budget.max_tasks:
                return []

            self._node_counter += 1
            irq_id = f"replan_irq_{self._node_counter}"
            self._active_interrupt_id = irq_id
            wave_val = self._wave_counter

        root_parent = "plan_1" if "plan_1" in ctx.graph else None
        edits: list[GraphEdit] = [
            AddTask(
                spec=TaskSpec(
                    id=irq_id,
                    state="replan",
                    input={
                        "wave": wave_val,
                        "trigger": trigger,
                        "source_task_id": source_task_id,
                        "is_interrupt": True,
                    },
                    metadata={"kind": "replan", "trigger": trigger},
                ),
                parent_id=root_parent,
            )
        ]
        # Preempt pending siblings AND attach pending wave replan continuations behind irq_id
        # so pruning Wave-1 siblings cannot terminate root plan_1 while irq_id's subtree runs.
        for sib in pending_siblings:
            edits.append(AddDep(task_id=sib.id, dep_id=irq_id))
        for rp in pending_replans:
            edits.append(AddDep(task_id=rp.id, dep_id=irq_id))
        return edits

    def clear_interrupt_if_active(self, task_id: str) -> None:
        with self._lock:
            if self._active_interrupt_id == task_id:
                self._active_interrupt_id = None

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
        planner_max_prompt_chars = (
            solver.config.planner_max_prompt_chars
            if getattr(solver.config, "planner_max_prompt_chars", None) is not None
            else getattr(solver.config, "max_prompt_chars", DEFAULT_MAX_PROMPT_CHARS)
        )
        worker_max_prompt_chars = (
            solver.config.worker_max_prompt_chars
            if getattr(solver.config, "worker_max_prompt_chars", None) is not None
            else getattr(solver.config, "max_prompt_chars", DEFAULT_MAX_PROMPT_CHARS)
        )
        worker_max_tool_steps = int(getattr(solver.config, "worker_max_tool_steps", 8))
        replan_max_tool_steps = int(getattr(solver.config, "replan_max_tool_steps", 3))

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
            if solver.config.allow_tool_synthesis:
                reg_tool = RegisterToolMetaTool(self.tool_registry)

                def _get_plan_tools() -> list[Tool]:
                    return [*self.tool_registry.get_all(), reg_tool]

                decision, call_usage = run_plan_step(
                    solver.planner_llm,
                    self.spec,
                    tools=self.tool_registry.get_all(),
                    note_hits=note_hits,
                    max_prompt_chars=planner_max_prompt_chars,
                    planner_tools=[reg_tool],
                    store=ctx.store,
                    run_dir=self.run_path,
                    task_id=task.id,
                    proc=ctx.proc,
                    tool_executor=lambda tname, targs, tctx: self.execute_tool(
                        {t.name: t for t in _get_plan_tools()}, tname, targs, tctx
                    ),
                    tools_provider=_get_plan_tools,
                )
            else:
                decision, call_usage = run_plan_step(
                    solver.planner_llm,
                    self.spec,
                    tools=self.tool_registry.get_all(),
                    note_hits=note_hits,
                    max_prompt_chars=planner_max_prompt_chars,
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
            ctx.proc.append("plan_created", {"summary": plan_summary, "tasks": [cs.id for cs in child_specs]})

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

            self.save_checkpoint_state()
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
            cancelled = self.cancel_token is not None and self.cancel_token.is_cancelled
            if cancelled or self.verified_result is not None:
                cancel_summary = "Cancelled" if cancelled else "Skipped after solution verified"
                self.update_node(task.id, status="cancelled", summary=cancel_summary)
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
                for s in list(reversed(ctx.graph.tasks()))[:16]
            ]

            directives = self.pop_directives(task.id)
            inline_directive = task.input.get("directive")
            if isinstance(inline_directive, str) and inline_directive.strip() and inline_directive.strip() not in directives:
                directives.append(inline_directive.strip())
            child_messages = self.pop_parent_messages(task.id)

            requested_tools = task.input.get("tools")
            assigned_tools = self.tool_registry.resolve(requested_tools)
            worker_tool_map: dict[str, Tool] = {t.name: t for t in assigned_tools}
            unassigned_catalog = (
                self.tool_registry.unassigned_catalog(set(worker_tool_map.keys()))
                if requested_tools is not None
                else []
            )

            def _request_worker_tool(tname: str) -> Tool | None:
                if tname == "register_tool" or tname.startswith("proc_"):
                    return None
                found = self.tool_registry.get(tname)
                if found is not None:
                    worker_tool_map[found.name] = found
                return found

            action, tool_trace, call_usage = run_worker_tool_loop(
                solver.worker_llm,
                spec=self.spec,
                task_id=task.id,
                instructions=instructions,
                deps_summary=deps_summary,
                graph_summary=graph_summary,
                directives=directives,
                child_messages=child_messages,
                duplicate_candidate_checker=lambda cand: self.check_duplicate_candidate(cand, task.id),
                tools=assigned_tools,
                note_index=self.notes,
                store=ctx.store,
                run_dir=self.run_path,
                max_tool_steps=worker_max_tool_steps,
                max_prompt_chars=worker_max_prompt_chars,
                proc=ctx.proc,
                tool_executor=lambda tname, targs, tctx: self.execute_tool(
                    worker_tool_map, tname, targs, tctx
                ),
                unassigned_tool_catalog=unassigned_catalog,
                request_tool_fn=_request_worker_tool if unassigned_catalog else None,
            )
            ctx.record_usage(
                prompt_tokens=call_usage.prompt_tokens,
                completion_tokens=call_usage.completion_tokens,
                total_tokens=call_usage.total_tokens,
                llm_calls=call_usage.llm_calls,
                cost_usd=call_usage.cost_usd,
            )
            self.add_role_usage("worker", call_usage)

            trace_out_max = (
                4000
                if worker_max_prompt_chars is None
                else max(400, min(2000, worker_max_prompt_chars // 6))
            )
            compact_evidence, trace_ref_id = summarize_tool_trace(
                tool_trace,
                ctx.store,
                task_id=task.id,
                output_max_chars=trace_out_max,
            )
            ok_tools = [t for t in tool_trace if t.get("ok")]

            if action.message is not None:
                parent_logical_id = task.input.get("parent_logical_id")
                self.post_message(
                    from_task_id=task.id,
                    draft=action.message,
                    parent_id=str(parent_logical_id) if parent_logical_id else None,
                )

            if action.note is not None:
                enriched_refs = list(action.note.artifact_refs)
                if trace_ref_id and trace_ref_id not in enriched_refs:
                    enriched_refs.append(trace_ref_id)
                for ev in compact_evidence:
                    for aref in ev.get("artifacts") or []:
                        if aref not in enriched_refs:
                            enriched_refs.append(aref)
                enriched_meta = dict(action.note.metadata)
                enriched_meta["grounded_by_tools"] = bool(ok_tools)
                if ok_tools:
                    enriched_meta["tools_used"] = [str(t.get("tool")) for t in ok_tools[-4:]]
                    last_out = ok_tools[-1].get("output")
                    if last_out is not None:
                        enriched_meta["last_tool_output"] = str(last_out)[:320]
                enriched_draft = NoteDraft(
                    note_id=action.note.note_id,
                    title=action.note.title,
                    summary=action.note.summary,
                    tags=list(action.note.tags),
                    artifact_refs=enriched_refs,
                    metadata=enriched_meta,
                )
                self.publish_note(enriched_draft, task_id=task.id)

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
                    cont_input: dict[str, Any] = {
                        "title": f"Continue {title}",
                        "instructions": f"{instructions}\nUser input ({req.request_id}): {json.dumps(answer, ensure_ascii=False)}",
                        "kind": "work",
                    }
                    if requested_tools is not None:
                        cont_input["tools"] = list(requested_tools)
                    return Spawn(
                        tasks=[],
                        then=TaskSpec(
                            id=cont_id,
                            state="execute_task",
                            input=cont_input,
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

            if action.action == "escalate":
                summary_msg = (
                    action.message.summary
                    if action.message is not None
                    else (action.summary or f"Task {task.id} escalated for replanner steering.")
                )
                if action.message is None:
                    self.post_message(
                        from_task_id=task.id,
                        draft=TaskMessageDraft(
                            to="replanner",
                            kind="request_steering",
                            summary=summary_msg,
                            artifact_refs=[trace_ref_id] if trace_ref_id else [],
                        ),
                        parent_id=str(task.input.get("parent_logical_id"))
                        if task.input.get("parent_logical_id")
                        else None,
                    )
                self.record_outcome(
                    task_id=task.id,
                    kind="escalation",
                    candidate=action.candidate,
                    diagnostics=summary_msg,
                    worker_summary=action.summary or None,
                )
                irq_edits = self.maybe_build_interrupt_edit(
                    ctx,
                    trigger="escalation",
                    source_task_id=task.id,
                )
                self.update_node(
                    task.id,
                    status="done",
                    summary=f"Escalated: {summary_msg[:180]}",
                    artifact_refs=[trace_ref_id] if trace_ref_id else (),
                )
                self.emit("task_completed", task_id=task.id, payload={"kind": node_kind, "escalated": True})
                esc_out: dict[str, Any] = {
                    "escalated": True,
                    "summary": summary_msg,
                }
                if compact_evidence:
                    esc_out["tool_evidence"] = compact_evidence
                if trace_ref_id:
                    esc_out["trace_ref_id"] = trace_ref_id
                return Done(
                    output=esc_out,
                    graph_edits=[*local_edits, *irq_edits],
                )

            if action.action == "fail":
                err_msg = action.error or "Worker reported unrecoverable failure."
                self.record_outcome(
                    task_id=task.id,
                    kind="task_fail",
                    diagnostics=err_msg,
                    worker_summary=action.summary or None,
                )
                self.post_message(
                    from_task_id=task.id,
                    draft=TaskMessageDraft(
                        to="replanner",
                        kind="dead_end",
                        summary=f"Task {task.id} failed: {err_msg}",
                        artifact_refs=[trace_ref_id] if trace_ref_id else [],
                    ),
                    parent_id=str(task.input.get("parent_logical_id"))
                    if task.input.get("parent_logical_id")
                    else None,
                )
                irq_edits = self.maybe_build_interrupt_edit(
                    ctx,
                    trigger="task_failure",
                    source_task_id=task.id,
                )
                self.update_node(task.id, status="failed", error=err_msg)
                self.emit("task_failed", task_id=task.id, payload={"error": err_msg})
                return Fail(error=err_msg, retryable=False, graph_edits=[*local_edits, *irq_edits])

            if action.action == "enqueue_subtask":
                sub = action.subtask
                if sub is None:
                    err_msg = "enqueue_subtask requires a subtask payload."
                    self.update_node(task.id, status="failed", error=err_msg)
                    self.emit("task_failed", task_id=task.id, payload={"error": err_msg})
                    return Fail(error=err_msg, retryable=False, graph_edits=local_edits)

                sub_id = sub.id if sub.id and sub.id not in ctx.graph else f"sub_{self.next_num()}"
                cont_id = f"{task.id}_cont_{self.next_num()}"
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
                        input={
                            "request": req_dict,
                            "title": sub.title,
                            "instructions": sub.instructions,
                            "parent_logical_id": cont_id,
                        },
                    )
                else:
                    sub_input: dict[str, Any] = {
                        "title": sub.title,
                        "instructions": sub.instructions,
                        "kind": "work",
                        "parent_logical_id": cont_id,
                    }
                    if sub.tools is not None:
                        sub_input["tools"] = list(sub.tools)
                    sub_spec = TaskSpec(
                        id=sub_id,
                        state="execute_task",
                        depends_on=list(sub.depends_on),
                        input=sub_input,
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
                cont_input_sub: dict[str, Any] = {
                    "title": f"Resume {title}",
                    "instructions": instructions,
                    "kind": "work",
                }
                if requested_tools is not None:
                    cont_input_sub["tools"] = list(requested_tools)
                return Spawn(
                    tasks=[sub_spec],
                    then=TaskSpec(
                        id=cont_id,
                        state="execute_task",
                        on_dep_failure="deliver",
                        input=cont_input_sub,
                    ),
                    graph_edits=local_edits,
                )

            if action.action == "drop_dep" or action.action == "note_only":
                summary_txt = action.summary or (
                    f"Dropped dependency {action.remove_dep_id}"
                    if action.action == "drop_dep"
                    else "Published discovery note"
                )
                note_art_refs = [trace_ref_id] if trace_ref_id is not None else []
                self.update_node(task.id, status="done", summary=summary_txt, artifact_refs=note_art_refs)
                self.emit("task_completed", task_id=task.id, payload={"kind": node_kind})
                out_payload: dict[str, Any] = {
                    "summary": summary_txt,
                    "dropped_dep": action.remove_dep_id,
                }
                if compact_evidence:
                    out_payload["tool_evidence"] = compact_evidence
                if trace_ref_id:
                    out_payload["trace_ref_id"] = trace_ref_id
                return Done(
                    output=out_payload,
                    graph_edits=local_edits,
                )

            self.claim_in_flight_candidate(action.candidate, task.id)
            inline_cand, spilled_ref = ctx.store.maybe_spill(
                action.candidate,
                self.budget.max_inline_bytes,
            )
            art_refs = [spilled_ref.ref_id] if spilled_ref is not None else []
            if trace_ref_id is not None and trace_ref_id not in art_refs:
                art_refs.append(trace_ref_id)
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

            verify_id = self.alloc_unique_id("verify", ctx)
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
                        "worker_summary": action.summary or None,
                        "tool_evidence": compact_evidence or None,
                        "trace_ref_id": trace_ref_id,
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
            self.release_in_flight_candidate(inline_cand)
            source_task_id = str(task.input.get("source_task_id") or task.id)
            worker_sum = task.input.get("worker_summary")
            self.record_outcome(
                task_id=source_task_id,
                kind="verified_pass" if vr.passed else "verified_fail",
                candidate=inline_cand,
                score=vr.score,
                diagnostics=str(vr.diagnostics or ""),
                worker_summary=str(worker_sum) if worker_sum else None,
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

            verify_proc_payload = {
                "verify_task_id": task.id,
                "source_task_id": source_task_id,
                "passed": vr.passed,
                "score": vr.score,
                "diagnostics": str(vr.diagnostics or "")[:1200],
                "candidate_key": self.resolve_candidate_key(inline_cand),
            }
            ctx.proc.append("verification_result", verify_proc_payload)
            if source_task_id != task.id:
                ctx.proc.store.append_log(
                    source_task_id,
                    "verification_linked",
                    verify_proc_payload,
                )

            prune_edits: list[GraphEdit] = []
            cancelled = self.cancel_token is not None and self.cancel_token.is_cancelled
            if vr.passed or cancelled:
                ancestors: set[str] = set()
                cur: str | None = task.id
                while cur is not None:
                    ancestors.add(cur)
                    snap = ctx.graph.get(cur)
                    cur = snap.parent_id if snap is not None else None

                prune_reason = "solution_verified" if vr.passed else "cancelled"
                prune_summary = "Pruned after verification" if vr.passed else "Pruned after cancellation"
                for snap in ctx.graph.tasks():
                    if snap.id in ancestors or snap.parent_id is None:
                        continue
                    if snap.state in ("execute_task", "ask_user") and snap.status in (
                        "pending",
                        "running",
                        "waiting",
                        "suspended",
                    ):
                        prune_edits.append(PruneBranch(task_id=snap.id, reason=prune_reason))
                        self.update_node(snap.id, status="cancelled", summary=prune_summary)
                        self.emit(
                            "branch_pruned",
                            task_id=snap.id,
                            payload={"reason": prune_reason},
                        )
            else:
                self.post_message(
                    from_task_id=source_task_id,
                    draft=TaskMessageDraft(
                        to="replanner",
                        kind="dead_end",
                        summary=f"Verification failed (score={vr.score}): {str(vr.diagnostics or '')[:300]}",
                        artifact_refs=art_refs,
                    ),
                )
                if getattr(self.solver.config, "irq_on_verify_failure", True):
                    prune_edits.extend(
                        self.maybe_build_interrupt_edit(
                            ctx,
                            trigger="verify_failure",
                            source_task_id=source_task_id,
                        )
                    )

            verify_output: dict[str, Any] = {
                "verified": vr.passed,
                "candidate": inline_cand,
                "verification": vr.model_dump(),
            }
            if task.input.get("worker_summary"):
                verify_output["worker_summary"] = task.input.get("worker_summary")
            if task.input.get("tool_evidence"):
                verify_output["tool_evidence"] = task.input.get("tool_evidence")
            if task.input.get("trace_ref_id"):
                verify_output["trace_ref_id"] = task.input.get("trace_ref_id")
            self.save_checkpoint_state()
            return Done(
                output=verify_output,
                artifacts=list(vr.artifacts),
                graph_edits=prune_edits,
            )

        @machine.state("replan")
        def replan_state(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Transition:
            self.clear_interrupt_if_active(task.id)
            if self.verified_result is not None:
                return Done(
                    output={
                        "verified": True,
                        "candidate": self.verified_solution,
                        "verification": self.verified_result.model_dump(),
                    }
                )

            wave = int(task.input.get("wave", 1))
            is_interrupt = bool(task.input.get("is_interrupt", False))
            trigger = str(task.input.get("trigger") or ("guidance" if task.input.get("guidance") else "wave_complete"))
            guidance = task.input.get("guidance")

            if not is_interrupt and not guidance and wave < self._wave_counter:
                return Done(output={"verified": False, "skipped": True, "superseded_by_wave": self._wave_counter})

            max_replans = solver.config.max_replans
            if (
                (max_replans is not None and self.stats.replans >= max_replans and not guidance)
                or (max_replans is not None and not is_interrupt and wave > max_replans)
                or (self.cancel_token is not None and self.cancel_token.is_cancelled)
            ):
                return Done(output={"verified": False, "stopped": True})

            self.upsert_node(
                LogicalTaskNode(
                    id=task.id,
                    title=f"Replan #{self.stats.replans + 1}" + (" [IRQ]" if is_interrupt else ""),
                    instructions=str(guidance or f"[{trigger}] Evaluate branch outcomes and adapt graph."),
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
                payload={"wave": wave, "trigger": trigger, "is_interrupt": is_interrupt, "guidance": guidance},
            )

            dep_outcomes: dict[str, DepOutcome] = {
                k: v
                if isinstance(v, DepOutcome)
                else DepOutcome(task_id=k, status="done", output=v)
                for k, v in deps.items()
            }
            note_hits = self.notes.search(str(guidance or self.spec.goal), limit=5)
            best_runs, failing_runs = self.contrastive_views(
                int(getattr(solver.config, "best_runs_k", 4)),
                int(getattr(solver.config, "failing_runs_k", 5)),
            )
            inbox_messages = self.drain_replanner_inbox(limit=8)
            pending_tasks = [
                {
                    "id": s.id,
                    "state": s.state,
                    "status": s.status,
                    "title": str(s.metadata.get("title") or s.input.get("title") or s.id),
                    "depends_on": list(s.depends_on),
                }
                for s in ctx.graph.tasks()
                if s.id != task.id
                and s.state in ("execute_task", "ask_user")
                and s.status in ("pending", "waiting")
            ]

            proc_mode = getattr(solver.config, "proc_interface", "guided")
            proc_ask_max_queries = int(getattr(solver.config, "proc_ask_max_queries", 4))

            def _record_proc_ask_worker_usage(delta: Usage) -> None:
                ctx.record_usage(
                    prompt_tokens=delta.prompt_tokens,
                    completion_tokens=delta.completion_tokens,
                    total_tokens=delta.total_tokens,
                    llm_calls=delta.llm_calls,
                    cost_usd=delta.cost_usd,
                )
                self.add_role_usage("worker", delta)

            proc_tools = build_proc_tools(
                ctx.proc.store,
                mode=proc_mode,
                worker_llm=solver.worker_llm,
                record_worker_usage=_record_proc_ask_worker_usage,
                max_queries=proc_ask_max_queries,
                existing_tool_names=[t.name for t in self.tool_registry.get_all()],
            )
            synth_meta_tools: list[Tool] = (
                [RegisterToolMetaTool(self.tool_registry)]
                if solver.config.allow_tool_synthesis
                else []
            )

            def _get_replan_tools() -> list[Tool]:
                return [*self.tool_registry.get_all(), *proc_tools, *synth_meta_tools]

            replan_tools = _get_replan_tools()

            decision, call_usage = run_replan_step(
                solver.planner_llm,
                spec=self.spec,
                graph_view=ctx.graph,
                dep_outcomes=dep_outcomes,
                note_hits=note_hits,
                best_verification=self.best_verification,
                best_runs=best_runs,
                failing_runs=failing_runs,
                inbox_messages=inbox_messages,
                pending_tasks=pending_tasks,
                trigger=trigger,
                guidance=str(guidance) if guidance is not None else None,
                tools=replan_tools,
                store=ctx.store,
                run_dir=self.run_path,
                task_id=task.id,
                max_tool_steps=replan_max_tool_steps,
                max_prompt_chars=planner_max_prompt_chars,
                duplicate_candidate_checker=lambda cand: self.check_duplicate_candidate(cand, task.id),
                proc=ctx.proc,
                tool_executor=lambda tname, targs, tctx: self.execute_tool(
                    {t.name: t for t in _get_replan_tools()}, tname, targs, tctx
                ),
                tested_candidate_keys=self.get_tested_candidate_keys(),
                proc_interface=proc_mode,
                tools_provider=_get_replan_tools,
                allow_tool_synthesis=solver.config.allow_tool_synthesis,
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

            pruned_set: set[str] = set()
            prune_edits: list[GraphEdit] = []
            for pid in decision.prune_task_ids:
                snap = ctx.graph.get(pid)
                if (
                    snap is not None
                    and snap.id not in ancestors
                    and snap.parent_id is not None
                    and snap.status in ("pending", "running", "waiting", "suspended")
                ):
                    pruned_set.add(pid)
                    prune_edits.append(PruneBranch(task_id=pid, reason="pruned_by_replanner"))
                    self.update_node(pid, status="cancelled", summary="Pruned by replanner")
                    with self._lock:
                        for req_id, req in list(self.pending_inputs.items()):
                            if req.task_id == pid:
                                self.pending_inputs.pop(req_id, None)
                    self.emit("branch_pruned", task_id=pid, payload={"reason": "pruned_by_replanner"})

            directive_edits: list[GraphEdit] = []
            for d in decision.directives:
                target_id = d.target_task_id
                if target_id in pruned_set:
                    continue
                snap = ctx.graph.get(target_id)
                if snap is not None and snap.status in ("pending", "waiting"):
                    self.add_directive(target_id, d.instruction_delta)
                    if snap.status == "pending":
                        directive_edits.append(
                            UpdateTask(
                                task_id=target_id,
                                input={"directive": d.instruction_delta},
                            )
                        )
                    self.emit(
                        "task_updated",
                        task_id=target_id,
                        payload={"directive": d.instruction_delta[:240], "from_replan": task.id},
                    )

            all_edits = [*prune_edits, *directive_edits]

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

            if decision.action == "steer" and not decision.tasks:
                surviving = [
                    s
                    for s in ctx.graph.tasks()
                    if s.id != task.id
                    and s.id not in pruned_set
                    and s.state in ("execute_task", "ask_user", "verify")
                    and s.status in ("pending", "running", "waiting", "suspended")
                ]
                if not surviving:
                    if (
                        decision.candidate is not None
                        and self.check_duplicate_candidate(decision.candidate, task.id) is None
                    ):
                        decision.action = "propose"
                    else:
                        recovery_id = f"work_recover_{self.next_num()}"
                        recovery_note = (
                            f" Continue search cleanly without repeating tested candidates."
                            if not decision.summary
                            else f" Steering note: {decision.summary}"
                        )
                        decision.action = "spawn_wave"
                        decision.tasks = [
                            PlannedTask(
                                id=recovery_id,
                                title="Follow-up steered exploration",
                                instructions=f"{self.spec.goal}\n{recovery_note}",
                                kind="work",
                            )
                        ]
                else:
                    surviving_ids = [s.id for s in surviving]
                    other_pending_replans = [
                        s
                        for s in ctx.graph.tasks()
                        if s.id != task.id
                        and s.id not in pruned_set
                        and s.state == "replan"
                        and s.status == "pending"
                    ]
                    # On an interrupt replan, siblings may already depend on task.id, so wire any uncovered
                    # surviving siblings onto an existing pending wave replan rather than Spawn(then=...) on task.id.
                    if other_pending_replans:
                        target_rp = other_pending_replans[-1]
                        for sid in surviving_ids:
                            if sid not in target_rp.depends_on and not any(
                                sid in rp.depends_on for rp in other_pending_replans
                            ):
                                all_edits.append(AddDep(task_id=target_rp.id, dep_id=sid))
                        self.update_node(task.id, status="done", summary=decision.summary or "Steered active siblings")
                        self.emit("task_completed", task_id=task.id, payload={"kind": "replan", "steered": True})
                        self.save_checkpoint_state()
                        return Done(
                            output={
                                "verified": False,
                                "steered": True,
                                "pruned": sorted(pruned_set),
                                "directives_count": len(directive_edits),
                                "summary": decision.summary,
                            },
                            graph_edits=all_edits,
                        )
                    elif not is_interrupt and not any(task.id in s.depends_on for s in surviving):
                        safety_replan_id = f"replan_safety_{self.next_num()}"
                        with self._lock:
                            self._wave_counter = max(self._wave_counter + 1, wave + 1)
                            next_wave_num = self._wave_counter
                        self.update_node(task.id, status="done", summary=decision.summary or "Steered active siblings")
                        self.emit("task_completed", task_id=task.id, payload={"kind": "replan", "steered": True})
                        self.save_checkpoint_state()
                        return Spawn(
                            tasks=[],
                            then=TaskSpec(
                                id=safety_replan_id,
                                state="replan",
                                depends_on=surviving_ids,
                                on_dep_failure="deliver",
                                input={"wave": next_wave_num, "trigger": "steer_continuation"},
                                metadata={"kind": "replan", "safety_net": True},
                            ),
                            graph_edits=all_edits,
                        )
                    else:
                        # Interrupt without any surviving pending replan continuation: spawn a follow-up wave
                        # or attach safety_net replan on parent root.
                        root_parent = "plan_1" if "plan_1" in ctx.graph else None
                        safety_replan_id = f"replan_safety_{self.next_num()}"
                        with self._lock:
                            self._wave_counter = max(self._wave_counter + 1, wave + 1)
                            next_wave_num = self._wave_counter
                        all_edits.append(
                            AddTask(
                                spec=TaskSpec(
                                    id=safety_replan_id,
                                    state="replan",
                                    depends_on=surviving_ids,
                                    on_dep_failure="deliver",
                                    input={"wave": next_wave_num, "trigger": "steer_continuation"},
                                    metadata={"kind": "replan", "safety_net": True},
                                ),
                                parent_id=root_parent,
                            )
                        )
                        self.update_node(task.id, status="done", summary=decision.summary or "Steered active siblings")
                        self.emit("task_completed", task_id=task.id, payload={"kind": "replan", "steered": True})
                        self.save_checkpoint_state()
                        return Done(
                            output={
                                "verified": False,
                                "steered": True,
                                "pruned": sorted(pruned_set),
                                "directives_count": len(directive_edits),
                                "summary": decision.summary,
                                "safety_replan_id": safety_replan_id,
                            },
                            graph_edits=all_edits,
                        )

            if decision.action == "propose":
                self.claim_in_flight_candidate(decision.candidate, task.id)
                inline_cand, spilled_ref = ctx.store.maybe_spill(
                    decision.candidate,
                    self.budget.max_inline_bytes,
                )
                verify_id = self.alloc_unique_id("verify", ctx)
                next_replan_id = f"replan_{self.next_num()}"
                with self._lock:
                    self._wave_counter = max(self._wave_counter + 1, wave + 1)
                    next_wave_num = self._wave_counter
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
                self.save_checkpoint_state()
                verify_spec = TaskSpec(
                    id=verify_id,
                    state="verify",
                    input={
                        "candidate": inline_cand,
                        "raw_ref_id": spilled_ref.ref_id if spilled_ref is not None else None,
                        "source_task_id": task.id,
                    },
                )
                return Spawn(
                    tasks=[verify_spec],
                    then=TaskSpec(
                        id=next_replan_id,
                        state="replan",
                        on_dep_failure="deliver",
                        input={"wave": next_wave_num},
                        metadata={"kind": "replan"},
                    ),
                    graph_edits=all_edits,
                )

            if (decision.action == "spawn_wave" or decision.action == "steer") and decision.tasks:
                with self._lock:
                    self._wave_counter = max(self._wave_counter + 1, wave + 1)
                    next_wave_num = self._wave_counter
                    existing = set(ctx.graph) | set(self.graph.nodes)
                    seq_tag = self._node_counter + 1
                    self._node_counter += 1

                    non_terminal_ids = {
                        s.id for s in ctx.graph.tasks() if s.status not in ("done", "failed", "cancelled")
                    }
                    sanitized_tasks: list[PlannedTask] = []
                    seen_raw_ids: set[str] = set()
                    for idx_t, pt in enumerate(decision.tasks):
                        raw_tid = pt.id.strip() or f"task_{idx_t + 1}"
                        if raw_tid in seen_raw_ids:
                            raw_tid = f"{raw_tid}_{idx_t + 1}"
                        seen_raw_ids.add(raw_tid)
                        sanitized_tasks.append(pt.model_copy(update={"id": raw_tid}))
                    planned_raw_ids = {pt.id for pt in sanitized_tasks}
                    sanitized_tasks = [
                        pt.model_copy(
                            update={
                                "depends_on": [
                                    dep
                                    for dep in pt.depends_on
                                    if dep != pt.id
                                    and (
                                        dep in planned_raw_ids
                                        or (dep in existing and dep not in ancestors and dep not in non_terminal_ids)
                                    )
                                ]
                            }
                        )
                        for pt in sanitized_tasks
                    ]

                    use_prefix = any(t.id in existing for t in sanitized_tasks)
                    prefix = f"w{next_wave_num}_{seq_tag}_" if (use_prefix or is_interrupt) else ""
                    next_specs = compile_plan_to_tasks(
                        PlanDecision(summary=decision.summary, tasks=sanitized_tasks),
                        wave_prefix=prefix,
                        existing_ids=existing,
                    )
                    self._node_counter += 1
                    next_replan_id = f"replan_{self._node_counter}"
                    while next_replan_id in existing or any(s.id == next_replan_id for s in next_specs):
                        self._node_counter += 1
                        next_replan_id = f"replan_{self._node_counter}"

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

                self.update_node(task.id, status="done", summary=decision.summary or f"Spawned wave {next_wave_num}")
                self.emit("task_completed", task_id=task.id, payload={"kind": "replan"})
                self.save_checkpoint_state()
                return Spawn(
                    tasks=next_specs,
                    then=TaskSpec(
                        id=next_replan_id,
                        state="replan",
                        on_dep_failure="deliver",
                        input={"wave": next_wave_num},
                        metadata={"kind": "replan"},
                    ),
                    graph_edits=all_edits,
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
                with self._lock:
                    self._wave_counter = max(self._wave_counter + 1, wave + 1)
                    next_wave_num = self._wave_counter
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
                self.save_checkpoint_state()
                return Spawn(
                    tasks=[ask_spec],
                    then=TaskSpec(
                        id=next_replan_id,
                        state="replan",
                        on_dep_failure="deliver",
                        input={"wave": next_wave_num},
                    ),
                    graph_edits=all_edits,
                )

            if decision.action == "fail":
                err_msg = decision.error or decision.summary or "Replanner reported unrecoverable failure."
                self.update_node(task.id, status="failed", error=err_msg)
                self.emit("task_failed", task_id=task.id, payload={"error": err_msg})
                self.save_checkpoint_state()
                return Fail(error=err_msg, retryable=False, graph_edits=all_edits)

            self.update_node(task.id, status="done", summary=decision.summary or "Stopped replanning.")
            self.emit("task_completed", task_id=task.id, payload={"kind": "replan"})
            self.save_checkpoint_state()
            return Done(
                output={"verified": False, "summary": decision.summary},
                graph_edits=all_edits,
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
        candidate_key_fn: Callable[[Any], str] | None = None,
    ) -> None:
        self.planner_llm = planner_llm
        self.worker_llm = worker_llm if worker_llm is not None else planner_llm
        self.tools = tuple(tools)
        self.note_index = note_index
        self.config = config if config is not None else SolverConfig()
        self.candidate_key_fn = candidate_key_fn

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
        if not meta_path.exists() or l1_snapshot is None:
            raise FileNotFoundError(f"Missing Solver checkpoint artifacts in {run_path}")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        spec = ProblemSpec.model_validate(meta["problem"])
        active_budget = budget if budget is not None else RunBudget.model_validate(meta["budget"])

        if graph_path.exists():
            graph = LogicalGraphSnapshot.model_validate_json(graph_path.read_text(encoding="utf-8"))
        else:
            reconstructed_nodes: dict[str, LogicalTaskNode] = {}
            for tid, td in l1_snapshot.get("tasks", {}).items():
                tstate = str(td.get("state") or "work")
                tkind: LogicalTaskKind = (
                    "plan"
                    if tstate == "plan"
                    else ("replan" if tstate == "replan" else ("verify" if tstate == "verify" else ("user_input" if tstate == "ask_user" else "work")))
                )
                reconstructed_nodes[tid] = LogicalTaskNode(
                    id=tid,
                    title=str((td.get("input") or {}).get("title") or tid),
                    instructions=str((td.get("input") or {}).get("instructions") or spec.goal),
                    kind=tkind,
                    status=td.get("status", "pending"),
                    depends_on=list(td.get("depends_on") or []),
                )
            graph = LogicalGraphSnapshot(
                run_id=str(meta["run_id"]),
                updated_at=_now_iso(),
                nodes=reconstructed_nodes,
            )

        if result_path.exists():
            prev_result = SolveResult.model_validate_json(result_path.read_text(encoding="utf-8"))
        else:
            raw_stats = meta.get("stats")
            raw_usage_by_role = meta.get("usage_by_role") or {}
            parsed_usage_by_role = {k: Usage.model_validate(v) for k, v in raw_usage_by_role.items()}
            agg_usage = Usage()
            for ru in parsed_usage_by_role.values():
                agg_usage = agg_usage.add(ru)
            prev_result = SolveResult(
                run_id=str(meta["run_id"]),
                run_dir=str(run_path),
                status=meta.get("status", "unverified"),
                best_candidate=meta.get("best_candidate"),
                best_verification=(
                    VerificationResult.model_validate(meta["best_verification"])
                    if meta.get("best_verification") is not None
                    else None
                ),
                usage=agg_usage,
                usage_by_role=parsed_usage_by_role,
                stats=SolveStats.model_validate(raw_stats) if isinstance(raw_stats, dict) else SolveStats(),
            )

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

        max_l1_suffix = 0
        for tid in l1_snapshot.get("tasks", {}):
            if "_" in tid:
                tail = tid.rsplit("_", 1)[-1]
                if tail.isdigit():
                    max_l1_suffix = max(max_l1_suffix, int(tail))
        resolved_node_counter = max(
            int(meta.get("node_counter", 0)),
            len(graph.nodes),
            len(l1_snapshot.get("tasks", {})),
            max_l1_suffix,
        )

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
            best_candidate=meta.get("best_candidate", prev_result.best_candidate),
            best_verification=(
                VerificationResult.model_validate(meta["best_verification"])
                if meta.get("best_verification") is not None
                else prev_result.best_verification
            ),
            verified_solution=(
                meta.get("verified_solution")
                if meta.get("verified_result") is not None
                else (prev_result.solution if prev_result.status == "verified" else None)
            ),
            verified_result=(
                VerificationResult.model_validate(meta["verified_result"])
                if meta.get("verified_result") is not None
                else (prev_result.verification if prev_result.status == "verified" else None)
            ),
            pending_inputs=pending_map,
            node_counter=resolved_node_counter,
            note_counter=int(meta.get("note_counter", 0)),
            unrolled_notes=list(meta.get("unrolled_notes", [])),
            run_outcomes=[RunOutcomeEntry.model_validate(x) for x in meta.get("run_outcomes", [])],
            replanner_inbox=[TaskMessage.model_validate(x) for x in meta.get("replanner_inbox", [])],
            task_directives=dict(meta.get("task_directives", {})),
            tested_candidate_keys=list(meta.get("tested_candidate_keys", [])),
            tool_cache_entries=dict(meta.get("tool_cache", {})),
            synthesized_tools=list(meta.get("synthesized_tools", [])),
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
                        run_outcomes=[e.model_dump() for e in runtime.run_outcomes[-200:]],
                        replanner_inbox=[m.model_dump() for m in runtime.replanner_inbox[-20:]],
                        task_directives=runtime.task_directives,
                        tested_candidate_keys=runtime.get_tested_candidate_keys(),
                        tool_cache=runtime.tool_cache.export_entries(),
                        synthesized_tools=runtime.tool_registry.export_specs(),
                        verified_solution=runtime.verified_solution,
                        verified_result=runtime.verified_result,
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
                t.get("status") in ("pending", "running")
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
                run_outcomes=[e.model_dump() for e in runtime.run_outcomes[-200:]],
                replanner_inbox=[m.model_dump() for m in runtime.replanner_inbox[-20:]],
                task_directives=runtime.task_directives,
                tested_candidate_keys=runtime.get_tested_candidate_keys(),
                tool_cache=runtime.tool_cache.export_entries(),
                synthesized_tools=runtime.tool_registry.export_specs(),
                verified_solution=runtime.verified_solution,
                verified_result=runtime.verified_result,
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
        run_outcomes: list[dict[str, Any]] | None = None,
        replanner_inbox: list[dict[str, Any]] | None = None,
        task_directives: dict[str, list[str]] | None = None,
        tested_candidate_keys: list[str] | None = None,
        tool_cache: dict[str, dict[str, Any]] | None = None,
        synthesized_tools: list[dict[str, Any]] | None = None,
        verified_solution: Any = None,
        verified_result: VerificationResult | None = None,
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
            "run_outcomes": run_outcomes or [],
            "replanner_inbox": replanner_inbox or [],
            "task_directives": task_directives or {},
            "tested_candidate_keys": tested_candidate_keys or [],
            "tool_cache": tool_cache or {},
            "synthesized_tools": synthesized_tools or [],
            "stats": result.stats.model_dump(),
            "usage_by_role": {k: v.model_dump() for k, v in result.usage_by_role.items()},
            "best_candidate": result.best_candidate,
            "best_verification": (
                result.best_verification.model_dump() if result.best_verification is not None else None
            ),
            "verified_solution": verified_solution,
            "verified_result": verified_result.model_dump() if verified_result is not None else None,
            "status": result.status,
        }
