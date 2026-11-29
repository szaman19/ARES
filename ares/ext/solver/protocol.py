"""Unit-testable L2 Planner/Worker/Replanner schemas, prompt bounds, and L1 graph compilers."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, model_validator

from ares.ext.llm.base import LLMClient, LLMMessage, LLMResponse
from ares.ext.memory.base import NoteHit, NoteIndex
from ares.ext.solver.models import ProblemSpec, VerificationResult
from ares.ext.tools.base import Tool, ToolContext, ToolResult
from ares.store import ArtifactStore
from ares.types import DepOutcome, GraphView, TaskSpec, Usage

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?```", re.DOTALL | re.IGNORECASE)

DEFAULT_MAX_PROMPT_CHARS = 12_000


class InputRequestDraft(BaseModel):
    """Structured user-I/O request emitted by a planner or worker LLM."""

    request_id: str
    prompt: str
    kind: Literal["text", "choice", "file", "json"] = "text"
    choices: list[str] | None = None
    input_schema: dict[str, Any] | None = None
    default: Any = None
    required: bool = True


class NoteDraft(BaseModel):
    """Structured discovery note produced by a worker or replanner."""

    note_id: str | None = None
    title: str
    summary: str
    tags: list[str] = Field(default_factory=list)
    artifact_refs: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class PlannedTask(BaseModel):
    """Single task planned by Planner/Replanner for compilation into L1 TaskSpecs."""

    id: str
    title: str
    instructions: str
    kind: Literal["work", "user_input", "combine"] = "work"
    depends_on: list[str] = Field(default_factory=list)
    input_request: InputRequestDraft | None = None


class PlanDecision(BaseModel):
    """Initial decomposition emitted by ``plan``."""

    summary: str = ""
    tasks: list[PlannedTask] = Field(default_factory=list)


class ToolCallSpec(BaseModel):
    """Tool invocation requested by a worker LLM."""

    name: str
    args: dict[str, Any] = Field(default_factory=dict)


class SubtaskDraft(BaseModel):
    """Local prerequisite or child task emitted by a worker."""

    id: str | None = None
    title: str
    instructions: str
    kind: Literal["work", "user_input"] = "work"
    depends_on: list[str] = Field(default_factory=list)
    input_request: InputRequestDraft | None = None


class WorkerAction(BaseModel):
    """Single-step decision emitted by a worker inside ``execute_task``."""

    action: Literal[
        "tool_call",
        "propose",
        "enqueue_subtask",
        "drop_dep",
        "ask_user",
        "fail",
        "note_only",
    ] = "propose"
    summary: str = ""
    tool_call: ToolCallSpec | None = None
    candidate: Any = None
    subtask: SubtaskDraft | None = None
    remove_dep_id: str | None = None
    prune_orphans: bool = True
    prune_task_id: str | None = None
    note: NoteDraft | None = None
    input_request: InputRequestDraft | None = None
    error: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_legacy_fields(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        copied = dict(data)
        if copied.get("action") == "ask_user" and copied.get("input_request") is None:
            if "request_id" in copied or "prompt" in copied:
                copied["input_request"] = {
                    "request_id": str(copied.get("request_id") or "req_1"),
                    "prompt": str(copied.get("prompt") or "Clarification required"),
                    "kind": copied.get("kind", "text"),
                    "choices": copied.get("choices"),
                    "input_schema": copied.get("input_schema"),
                    "default": copied.get("default"),
                    "required": bool(copied.get("required", True)),
                }
        return copied


class ReplanDecision(BaseModel):
    """Wave-level adaptation emitted by ``replan``."""

    action: Literal["spawn_wave", "propose", "ask_user", "stop", "fail"] = "stop"
    summary: str = ""
    prune_task_ids: list[str] = Field(default_factory=list)
    tasks: list[PlannedTask] = Field(default_factory=list)
    candidate: Any = None
    note: NoteDraft | None = None
    input_request: InputRequestDraft | None = None
    error: str | None = None


def _clip(text: str, max_chars: int) -> str:
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    if max_chars <= 20:
        return text[:max_chars]
    return text[: max_chars - 15] + "\n...[bounded]"


def _strip_markup_and_think(raw: str) -> str:
    cleaned = _THINK_RE.sub("", raw).strip()
    if cleaned.startswith("```"):
        first_nl = cleaned.find("\n")
        inner = cleaned[first_nl + 1 :] if first_nl != -1 else cleaned[3:]
        inner = inner.rstrip()
        if inner.endswith("```"):
            inner = inner[:-3]
        return inner.strip()
    match = _FENCE_RE.search(cleaned)
    if match and not (cleaned.startswith("{") or cleaned.startswith("[")):
        return match.group(1).strip()
    return cleaned


def _usage_from_llm(resp: LLMResponse) -> Usage:
    u = resp.usage
    total = u.total_tokens or (u.prompt_tokens + u.completion_tokens)
    return Usage(
        prompt_tokens=u.prompt_tokens,
        completion_tokens=u.completion_tokens,
        total_tokens=total,
        llm_calls=1,
        cost_usd=0.0,
    )


def _format_problem_summary(spec: ProblemSpec) -> dict[str, Any]:
    return {
        "goal": spec.goal,
        "constraints": spec.constraints[:12],
        "data_sources": [
            {"name": ds.name, "kind": ds.kind, "uri": ds.uri, "description": _clip(ds.description, 160)}
            for ds in spec.data_sources[:12]
        ],
        "context_artifacts": [r.ref_id for r in spec.context_artifacts[:12]],
    }


def _format_tools_summary(tools: Sequence[Tool]) -> list[dict[str, Any]]:
    return [
        {
            "name": t.name,
            "description": _clip(t.description, 160),
            "parameters_schema": t.parameters_schema,
        }
        for t in tools[:16]
    ]


def _format_notes_summary(note_hits: Sequence[NoteHit]) -> list[dict[str, Any]]:
    return [
        {
            "note_id": h.note.note_id,
            "title": _clip(h.note.title, 100),
            "summary": _clip(h.note.summary, 280),
            "tags": h.note.tags[:6],
            "artifact_refs": h.note.artifact_refs[:6],
            "parent_note_id": h.note.parent_note_id,
            "score": h.score,
        }
        for h in list(note_hits)[:6]
    ]


def build_bounded_prompt(
    sections: Sequence[tuple[str, Any]],
    *,
    max_chars: int = DEFAULT_MAX_PROMPT_CHARS,
) -> str:
    """Serialize prompt sections under a strict O(1) ``max_chars`` ceiling."""
    rendered_parts: list[str] = []
    remaining = max_chars
    n_sections = max(1, len(sections))

    for idx, (label, value) in enumerate(sections):
        if remaining <= 32:
            break
        if isinstance(value, str):
            body = value
        else:
            body = json.dumps(value, ensure_ascii=False, default=str)
        slots_left = max(1, n_sections - idx)
        fair_share = max(200, (remaining - (slots_left - 1) * 40) // slots_left)
        if idx == n_sections - 1:
            fair_share = remaining
        header = f"## {label}\n"
        budget_for_body = max(40, min(remaining, fair_share) - len(header) - 2)
        part = header + _clip(body, budget_for_body)
        rendered_parts.append(part)
        remaining -= len(part) + 2

    combined = "\n\n".join(rendered_parts)
    return _clip(combined, max_chars)


def compile_plan_to_tasks(
    decision: PlanDecision,
    *,
    wave_prefix: str = "",
    existing_ids: set[str] | frozenset[str] = frozenset(),
) -> list[TaskSpec]:
    """Translate a ``PlanDecision`` into acyclic L1 ``TaskSpec`` objects."""
    if not decision.tasks:
        raise ValueError("PlanDecision.tasks must contain at least one planned task.")

    id_map: dict[str, str] = {}
    planned_ids: set[str] = set()
    for pt in decision.tasks:
        raw_id = pt.id.strip()
        if not raw_id:
            raise ValueError("PlannedTask.id must be non-empty.")
        mapped_id = f"{wave_prefix}{raw_id}" if wave_prefix else raw_id
        if mapped_id in planned_ids or mapped_id in existing_ids:
            raise ValueError(f"Duplicate or colliding task id in plan: {mapped_id!r}")
        id_map[raw_id] = mapped_id
        planned_ids.add(mapped_id)

    specs: list[TaskSpec] = []
    adj: dict[str, list[str]] = {mapped: [] for mapped in planned_ids}
    in_degree: dict[str, int] = {mapped: 0 for mapped in planned_ids}

    for pt in decision.tasks:
        tid = id_map[pt.id.strip()]
        resolved_deps: list[str] = []
        for dep in pt.depends_on:
            mapped_dep = id_map.get(dep, dep)
            if mapped_dep == tid:
                raise ValueError(f"PlannedTask {tid!r} cannot depend on itself.")
            if mapped_dep not in planned_ids and mapped_dep not in existing_ids:
                raise ValueError(
                    f"PlannedTask {tid!r} depends on unknown task {dep!r}."
                )
            if mapped_dep not in resolved_deps:
                resolved_deps.append(mapped_dep)
                if mapped_dep in planned_ids:
                    adj[mapped_dep].append(tid)
                    in_degree[tid] += 1

        if pt.kind == "user_input":
            req_dict = (
                pt.input_request.model_dump()
                if pt.input_request is not None
                else {
                    "request_id": f"req_{tid}",
                    "prompt": pt.instructions or pt.title,
                    "kind": "text",
                    "required": True,
                }
            )
            specs.append(
                TaskSpec(
                    id=tid,
                    state="ask_user",
                    depends_on=resolved_deps,
                    input={"request": req_dict, "title": pt.title, "instructions": pt.instructions},
                    metadata={"title": pt.title, "instructions": pt.instructions, "kind": "user_input"},
                )
            )
        else:
            specs.append(
                TaskSpec(
                    id=tid,
                    state="execute_task",
                    depends_on=resolved_deps,
                    on_dep_failure="deliver" if pt.kind == "combine" else "fail",
                    input={
                        "title": pt.title,
                        "instructions": pt.instructions,
                        "kind": pt.kind,
                    },
                    metadata={
                        "title": pt.title,
                        "instructions": pt.instructions,
                        "kind": pt.kind,
                    },
                )
            )

    queue = [tid for tid, deg in in_degree.items() if deg == 0]
    visited = 0
    while queue:
        cur = queue.pop(0)
        visited += 1
        for nxt in adj[cur]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)
    if visited != len(planned_ids):
        raise ValueError("Cycle detected in PlanDecision task dependencies.")

    return specs


def validate_worker_scope(
    action: WorkerAction,
    *,
    worker_task_id: str,
    worker_depends_on: Sequence[str],
    allowed_drop_targets: Sequence[str] = (),
) -> tuple[bool, str | None]:
    """Enforce local mutation scope on worker actions (rejecting global sibling prunes)."""
    if action.prune_task_id is not None:
        return (
            False,
            f"Worker {worker_task_id!r} cannot prune branch {action.prune_task_id!r}; "
            "global branch pruning is restricted to Planner/Replanner.",
        )

    if action.action == "drop_dep" or (action.remove_dep_id is not None and action.action != "enqueue_subtask"):
        dep_id = action.remove_dep_id
        if not dep_id:
            return False, "drop_dep requires non-empty remove_dep_id."
        if dep_id not in worker_depends_on and dep_id not in allowed_drop_targets:
            return (
                False,
                f"Worker {worker_task_id!r} may only remove its own dependencies, not {dep_id!r}.",
            )

    return True, None


def _parse_model_response(
    resp: LLMResponse,
    model_cls: type[BaseModel],
    *,
    plain_text_fallback: Any = None,
) -> BaseModel:
    if isinstance(resp.parsed, model_cls):
        return resp.parsed
    if isinstance(resp.parsed, dict):
        return model_cls.model_validate(resp.parsed)

    cleaned = _strip_markup_and_think(resp.text or "")
    if not cleaned:
        if plain_text_fallback is not None:
            return plain_text_fallback("")
        return model_cls.model_validate({})

    try:
        decoded = json.loads(cleaned)
    except json.JSONDecodeError:
        if plain_text_fallback is not None and not cleaned.lstrip().startswith(("{", "[")):
            return plain_text_fallback(cleaned)
        raise

    if isinstance(decoded, dict):
        return model_cls.model_validate(decoded)
    if plain_text_fallback is not None:
        return plain_text_fallback(decoded)
    raise ValueError(f"Expected JSON object for {model_cls.__name__}, got {type(decoded).__name__}")


def run_plan_step(
    planner_llm: LLMClient,
    spec: ProblemSpec,
    *,
    tools: Sequence[Tool] = (),
    note_hits: Sequence[NoteHit] = (),
    max_prompt_chars: int = DEFAULT_MAX_PROMPT_CHARS,
) -> tuple[PlanDecision, Usage]:
    """Run a single Planner LLM call and return a validated ``PlanDecision`` + ``Usage``."""
    system_prompt = (
        "You are the ARES Planner. Decompose the goal into a concise, acyclic task DAG "
        "as JSON matching PlanDecision: {\"summary\": str, \"tasks\": [{\"id\": str, "
        "\"title\": str, \"instructions\": str, \"kind\": \"work\"|\"user_input\"|\"combine\", "
        "\"depends_on\": [str]}]}. Keep task IDs short ASCII identifiers."
    )
    sections: list[tuple[str, Any]] = [
        ("Problem", _format_problem_summary(spec)),
        ("AvailableTools", _format_tools_summary(tools)),
    ]
    if note_hits:
        sections.append(("RelevantNotes", _format_notes_summary(note_hits)))

    user_prompt = build_bounded_prompt(sections, max_chars=max_prompt_chars - len(system_prompt) - 100)

    messages = [LLMMessage(role="user", content=user_prompt)]
    total_usage = Usage()
    last_err: Exception | None = None

    for attempt in range(2):
        resp = planner_llm.complete(
            messages,
            system=system_prompt,
            response_model=PlanDecision,
            temperature=0.0,
        )
        total_usage = total_usage.add(_usage_from_llm(resp))
        try:
            parsed = _parse_model_response(
                resp,
                PlanDecision,
                plain_text_fallback=lambda txt: PlanDecision(summary=str(txt or "")),
            )
            assert isinstance(parsed, PlanDecision)
            return parsed, total_usage
        except (ValidationError, json.JSONDecodeError, ValueError) as exc:
            last_err = exc
            if attempt == 0:
                messages = [
                    *messages,
                    LLMMessage(role="assistant", content=_clip(resp.text or "", 400)),
                    LLMMessage(
                        role="user",
                        content=f"Invalid PlanDecision JSON ({exc}). Return ONLY valid JSON.",
                    ),
                ]
    raise ValueError(f"Planner failed to emit valid PlanDecision: {last_err}")


def run_worker_tool_loop(
    worker_llm: LLMClient,
    *,
    spec: ProblemSpec,
    task_id: str,
    instructions: str,
    deps_summary: Any = None,
    graph_summary: Any = None,
    tools: Sequence[Tool] = (),
    note_index: NoteIndex | None = None,
    store: ArtifactStore | None = None,
    run_dir: Path | None = None,
    max_tool_steps: int = 6,
    max_prompt_chars: int = DEFAULT_MAX_PROMPT_CHARS,
) -> tuple[WorkerAction, list[dict[str, Any]], Usage]:
    """Run a bounded single-task worker loop supporting tool calls inside an ARES task frame."""
    tool_map = {t.name: t for t in tools}
    active_store = store if store is not None else ArtifactStore()
    tool_ctx = ToolContext(store=active_store, task_id=task_id, run_dir=run_dir)

    system_prompt = (
        "You are an ARES Worker executing one isolated task frame. "
        "Return JSON matching WorkerAction. Use action='tool_call' with "
        "tool_call={\"name\": ..., \"args\": {...}} to inspect data or run tools; "
        "when ready, return action='propose' with candidate=..., "
        "or action='enqueue_subtask'|'drop_dep'|'ask_user'|'note_only'|'fail'. "
        "Never attempt to prune unrelated sibling branches."
    )

    note_hits = note_index.search(instructions or spec.goal, limit=5) if note_index is not None else []
    tool_trace: list[dict[str, Any]] = []
    total_usage = Usage()
    repair_hint: str | None = None

    for step in range(max_tool_steps + 1):
        sections: list[tuple[str, Any]] = [
            ("Problem", _format_problem_summary(spec)),
            ("Task", {"task_id": task_id, "instructions": instructions}),
        ]
        if deps_summary:
            sections.append(("Dependencies", deps_summary))
        if graph_summary:
            sections.append(("GraphContext", graph_summary))
        if note_hits:
            sections.append(("RelevantNotes", _format_notes_summary(note_hits)))
        if tools:
            sections.append(("Tools", _format_tools_summary(tools)))
        if tool_trace:
            sections.append(("ToolTrace", tool_trace[-4:]))
        if repair_hint:
            sections.append(("Correction", repair_hint))

        budget_chars = max(512, max_prompt_chars - len(system_prompt) - 100)
        user_prompt = build_bounded_prompt(sections, max_chars=budget_chars)

        resp = worker_llm.complete(
            [LLMMessage(role="user", content=user_prompt)],
            system=system_prompt,
            response_model=WorkerAction,
            temperature=0.0,
        )
        total_usage = total_usage.add(_usage_from_llm(resp))
        repair_hint = None

        try:
            parsed = _parse_model_response(
                resp,
                WorkerAction,
                plain_text_fallback=lambda txt: WorkerAction(action="propose", candidate=txt),
            )
            assert isinstance(parsed, WorkerAction)
        except (ValidationError, json.JSONDecodeError, ValueError) as exc:
            repair_hint = f"Previous response was invalid JSON/schema ({exc}). Emit valid WorkerAction JSON."
            if step >= max_tool_steps:
                return (
                    WorkerAction(action="fail", error=f"Worker returned invalid output: {exc}"),
                    tool_trace,
                    total_usage,
                )
            continue

        if parsed.action != "tool_call":
            return parsed, tool_trace, total_usage

        if step >= max_tool_steps:
            return (
                WorkerAction(
                    action="fail",
                    error=f"Worker exceeded max_tool_steps={max_tool_steps} without terminal action.",
                ),
                tool_trace,
                total_usage,
            )

        tc = parsed.tool_call
        if tc is None or tc.name not in tool_map:
            missing_name = tc.name if tc is not None else "<missing>"
            tool_res = ToolResult(
                ok=False,
                error=f"Unknown tool {missing_name!r}; available: {sorted(tool_map.keys())}",
            )
        else:
            try:
                tool_res = tool_map[tc.name].execute(tc.args, tool_ctx)
            except Exception as exc:  # noqa: BLE001
                tool_res = ToolResult(ok=False, error=f"Tool {tc.name!r} raised {type(exc).__name__}: {exc}")

        trace_entry = {
            "step": step + 1,
            "tool": tc.name if tc is not None else None,
            "args": tc.args if tc is not None else {},
            "ok": tool_res.ok,
            "output": _clip(json.dumps(tool_res.output, ensure_ascii=False, default=str), 1000)
            if tool_res.output is not None
            else None,
            "error": _clip(tool_res.error, 300) if tool_res.error else None,
            "artifacts": [a.ref_id for a in tool_res.artifacts],
        }
        tool_trace.append(trace_entry)

    return (
        WorkerAction(action="fail", error="Worker tool loop terminated unexpectedly."),
        tool_trace,
        total_usage,
    )


def run_replan_step(
    planner_llm: LLMClient,
    *,
    spec: ProblemSpec,
    graph_view: GraphView,
    dep_outcomes: dict[str, DepOutcome],
    note_hits: Sequence[NoteHit] = (),
    best_verification: VerificationResult | None = None,
    guidance: str | None = None,
    tools: Sequence[Tool] = (),
    max_prompt_chars: int = DEFAULT_MAX_PROMPT_CHARS,
) -> tuple[ReplanDecision, Usage]:
    """Run a single Replanner LLM call over bounded GraphView, DepOutcomes, and NoteHits."""
    system_prompt = (
        "You are the ARES Replanner. Inspect completed/failed branch outcomes and shared notes. "
        "Return JSON matching ReplanDecision with action='propose' (synthesizing candidate=...), "
        "action='spawn_wave' (with tasks=[...]), action='ask_user', or action='stop'. "
        "Optionally specify prune_task_ids=[...] to cancel stalled sibling branches."
    )

    graph_summary = [
        {
            "id": s.id,
            "state": s.state,
            "status": s.status,
            "depends_on": list(s.depends_on),
            "error": _clip(s.error, 140) if s.error else None,
        }
        for s in graph_view.tasks()[:24]
    ]
    outcomes_summary = {
        k: {
            "status": v.status,
            "output": _clip(json.dumps(v.output, ensure_ascii=False, default=str), 300)
            if v.output is not None
            else None,
            "error": _clip(v.error, 140) if v.error else None,
        }
        for k, v in list(dep_outcomes.items())[:16]
    }

    sections: list[tuple[str, Any]] = [
        ("Problem", _format_problem_summary(spec)),
        ("DepOutcomes", outcomes_summary),
        ("GraphSummary", graph_summary),
    ]
    if note_hits:
        sections.append(("NoteHits", _format_notes_summary(note_hits)))
    if best_verification is not None:
        sections.append(
            (
                "BestVerification",
                {
                    "passed": best_verification.passed,
                    "score": best_verification.score,
                    "diagnostics": _clip(str(best_verification.diagnostics), 300),
                },
            )
        )
    if guidance:
        sections.append(("CallerGuidance", guidance))
    if tools:
        sections.append(("AvailableTools", _format_tools_summary(tools)))

    user_prompt = build_bounded_prompt(sections, max_chars=max_prompt_chars - len(system_prompt) - 100)
    messages = [LLMMessage(role="user", content=user_prompt)]
    total_usage = Usage()
    last_err: Exception | None = None

    for attempt in range(2):
        resp = planner_llm.complete(
            messages,
            system=system_prompt,
            response_model=ReplanDecision,
            temperature=0.0,
        )
        total_usage = total_usage.add(_usage_from_llm(resp))
        try:
            parsed = _parse_model_response(
                resp,
                ReplanDecision,
                plain_text_fallback=lambda txt: ReplanDecision(action="propose", candidate=txt),
            )
            assert isinstance(parsed, ReplanDecision)
            return parsed, total_usage
        except (ValidationError, json.JSONDecodeError, ValueError) as exc:
            last_err = exc
            if attempt == 0:
                messages = [
                    *messages,
                    LLMMessage(role="assistant", content=_clip(resp.text or "", 400)),
                    LLMMessage(
                        role="user",
                        content=f"Invalid ReplanDecision JSON ({exc}). Return ONLY valid JSON.",
                    ),
                ]
    raise ValueError(f"Replanner failed to emit valid ReplanDecision: {last_err}")
