"""Unit-testable L2 Planner/Worker/Replanner schemas, prompt bounds, and L1 graph compilers."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Sequence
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

DEFAULT_MAX_PROMPT_CHARS: int | None = None


class TaskMessageDraft(BaseModel):
    """Structured message emitted by a worker or child task to the replanner or parent task."""

    to: Literal["replanner", "parent"] = "replanner"
    kind: Literal["dead_end", "discovery", "blocked", "request_steering", "child_report"] = "discovery"
    summary: str
    suggested_prune_ids: list[str] = Field(default_factory=list)
    artifact_refs: list[str] = Field(default_factory=list)


class TaskMessage(TaskMessageDraft):
    """Delivered communication packet with sender identity and wave metadata."""

    msg_id: str
    from_task_id: str
    wave: int = 1


class TaskDirective(BaseModel):
    """Targeted steering instruction pushed from Replanner to a pending or downstream task."""

    target_task_id: str
    instruction_delta: str


class RunOutcomeEntry(BaseModel):
    """Compact cross-wave execution outcome record used for contrastive replanning."""

    entry_id: str
    task_id: str
    wave: int = 1
    kind: Literal["verified_pass", "verified_fail", "task_fail", "escalation"]
    candidate_key: str | None = None
    candidate_preview: str | None = None
    score: float | None = None
    diagnostics: str = ""
    worker_summary: str | None = None


def canonical_candidate_key(candidate: Any) -> str:
    """Compute a deterministic canonical key for candidate deduplication across waves."""
    if isinstance(candidate, str):
        normalized = candidate.strip()
    else:
        try:
            normalized = json.dumps(candidate, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
        except TypeError:
            normalized = str(candidate)
    if len(normalized) <= 160:
        return normalized
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:24]
    return f"sha256:{digest}"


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
        "escalate",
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
    message: TaskMessageDraft | None = None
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
    """Wave-level or interrupt-driven adaptation emitted by ``replan``."""

    action: Literal["tool_call", "spawn_wave", "steer", "propose", "ask_user", "stop", "fail"] = "stop"
    summary: str = ""
    tool_call: ToolCallSpec | None = None
    prune_task_ids: list[str] = Field(default_factory=list)
    directives: list[TaskDirective] = Field(default_factory=list)
    tasks: list[PlannedTask] = Field(default_factory=list)
    candidate: Any = None
    note: NoteDraft | None = None
    input_request: InputRequestDraft | None = None
    error: str | None = None


def _clip(text: str, max_chars: int | None) -> str:
    if max_chars is None:
        return text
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


def _format_notes_summary(
    note_hits: Sequence[NoteHit],
    *,
    field_max_chars: int | None = 800,
) -> list[dict[str, Any]]:
    formatted: list[dict[str, Any]] = []
    for h in list(note_hits)[:6]:
        summary_val = h.note.summary if field_max_chars is None else _clip(h.note.summary, field_max_chars)
        entry: dict[str, Any] = {
            "note_id": h.note.note_id,
            "title": h.note.title if field_max_chars is None else _clip(h.note.title, 160),
            "summary": summary_val,
            "tags": h.note.tags[:6],
            "artifact_refs": h.note.artifact_refs[:6],
            "parent_note_id": h.note.parent_note_id,
            "score": h.score,
        }
        meta = h.note.metadata or {}
        if "grounded_by_tools" in meta:
            entry["grounded_by_tools"] = bool(meta["grounded_by_tools"])
        if meta.get("tools_used"):
            entry["tools_used"] = list(meta["tools_used"])[:4]
        if meta.get("last_tool_output"):
            raw_out = str(meta["last_tool_output"])
            entry["last_tool_output"] = raw_out if field_max_chars is None else _clip(raw_out, field_max_chars)
        formatted.append(entry)
    return formatted


def summarize_tool_trace(
    tool_trace: Sequence[dict[str, Any]],
    store: ArtifactStore | None = None,
    *,
    task_id: str = "task",
    output_max_chars: int | None = 1200,
) -> tuple[list[dict[str, Any]], str | None]:
    """Build a bounded tool evidence digest and optionally spill full trace to ArtifactStore."""
    if not tool_trace:
        return [], None

    trace_ref_id: str | None = None
    if store is not None:
        serialized = json.dumps(list(tool_trace), ensure_ascii=False, default=str)
        if len(serialized.encode("utf-8")) > 1024:
            ref = store.put_text(
                serialized,
                mime_type="application/json",
                name=f"tool_trace_{task_id}.json",
            )
            trace_ref_id = ref.ref_id

    compact: list[dict[str, Any]] = []
    for item in list(tool_trace)[-4:]:
        raw_out = str(item.get("output") or "") if item.get("output") is not None else None
        out_val = raw_out if (raw_out is None or output_max_chars is None) else _clip(raw_out, output_max_chars)
        compact.append(
            {
                "tool": item.get("tool"),
                "ok": bool(item.get("ok")),
                "output": out_val,
                "error": _clip(str(item.get("error") or ""), 240) if item.get("error") else None,
                "artifacts": list(item.get("artifacts") or [])[:4],
            }
        )
    return compact, trace_ref_id


def build_bounded_prompt(
    sections: Sequence[tuple[str, Any]],
    *,
    max_chars: int | None = None,
) -> str:
    """Serialize prompt sections proportionally, or without hard clipping when ``max_chars`` is None."""
    serialized_sections: list[tuple[str, str]] = []
    for label, value in sections:
        body = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
        serialized_sections.append((label, body))

    if not serialized_sections:
        return ""

    if max_chars is None or max_chars <= 0:
        return "\n\n".join(f"## {label}\n{body}" for label, body in serialized_sections)

    rendered_parts: list[str] = []
    remaining = max_chars
    n_sections = len(serialized_sections)

    for idx, (label, body) in enumerate(serialized_sections):
        if remaining <= 32:
            break
        header = f"## {label}\n"
        slots_left = max(1, n_sections - idx)
        # Dynamic slack allocation: smaller sections take only what they need, preserving budget for larger sections
        target_share = max(200, (remaining - (slots_left - 1) * 40) // slots_left)
        if idx == n_sections - 1 or len(body) + len(header) + 2 <= target_share:
            budget_for_body = max(40, remaining - len(header) - 2)
        else:
            budget_for_body = max(40, min(remaining, target_share) - len(header) - 2)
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


def _prompt_budget_for_body(max_prompt_chars: int | None, system_prompt: str) -> int | None:
    if max_prompt_chars is None or max_prompt_chars <= 0:
        return None
    return max(512, max_prompt_chars - len(system_prompt) - 100)


def _format_outcome_entries(entries: Sequence[RunOutcomeEntry], *, diag_max_chars: int | None = 500) -> list[dict[str, Any]]:
    formatted: list[dict[str, Any]] = []
    for e in entries:
        item: dict[str, Any] = {
            "entry_id": e.entry_id,
            "task_id": e.task_id,
            "wave": e.wave,
            "kind": e.kind,
        }
        if e.candidate_preview is not None:
            item["candidate"] = e.candidate_preview
        if e.score is not None:
            item["score"] = e.score
        if e.diagnostics:
            item["diagnostics"] = e.diagnostics if diag_max_chars is None else _clip(e.diagnostics, diag_max_chars)
        if e.worker_summary:
            item["worker_summary"] = e.worker_summary if diag_max_chars is None else _clip(e.worker_summary, diag_max_chars)
        formatted.append(item)
    return formatted


def _format_task_messages(messages: Sequence[TaskMessage], *, summary_max_chars: int | None = 500) -> list[dict[str, Any]]:
    return [
        {
            "msg_id": m.msg_id,
            "from_task_id": m.from_task_id,
            "to": m.to,
            "kind": m.kind,
            "wave": m.wave,
            "summary": m.summary if summary_max_chars is None else _clip(m.summary, summary_max_chars),
            "suggested_prune_ids": list(m.suggested_prune_ids)[:6],
            "artifact_refs": list(m.artifact_refs)[:6],
        }
        for m in messages
    ]


def run_plan_step(
    planner_llm: LLMClient,
    spec: ProblemSpec,
    *,
    tools: Sequence[Tool] = (),
    note_hits: Sequence[NoteHit] = (),
    max_prompt_chars: int | None = DEFAULT_MAX_PROMPT_CHARS,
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
        note_limit = None if max_prompt_chars is None else max(200, max_prompt_chars // 24)
        sections.append(("RelevantNotes", _format_notes_summary(note_hits, field_max_chars=note_limit)))

    user_prompt = build_bounded_prompt(sections, max_chars=_prompt_budget_for_body(max_prompt_chars, system_prompt))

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
    directives: Sequence[str] = (),
    child_messages: Sequence[TaskMessage] = (),
    duplicate_candidate_checker: Callable[[Any], str | None] | None = None,
    tools: Sequence[Tool] = (),
    note_index: NoteIndex | None = None,
    store: ArtifactStore | None = None,
    run_dir: Path | None = None,
    max_tool_steps: int = 8,
    max_prompt_chars: int | None = DEFAULT_MAX_PROMPT_CHARS,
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
        "action='escalate' with message={\"to\": \"replanner\"|\"parent\", \"kind\": \"dead_end\"|\"discovery\"|\"blocked\"|\"request_steering\", \"summary\": ...} "
        "to wake the replanner or report to parent mid-wave, "
        "or action='enqueue_subtask'|'drop_dep'|'ask_user'|'note_only'|'fail'. "
        "Never attempt to prune unrelated sibling branches directly."
    )

    note_hits = note_index.search(instructions or spec.goal, limit=5) if note_index is not None else []
    note_field_max = None if max_prompt_chars is None else max(200, max_prompt_chars // 24)
    trace_out_max = None if max_prompt_chars is None else max(400, min(2000, max_prompt_chars // 6))
    tool_trace: list[dict[str, Any]] = []
    total_usage = Usage()
    repair_hint: str | None = None

    for step in range(max_tool_steps + 1):
        sections: list[tuple[str, Any]] = [
            ("Problem", _format_problem_summary(spec)),
            ("Task", {"task_id": task_id, "instructions": instructions}),
        ]
        if directives:
            sections.append(("ReplannerDirectives", list(directives)))
        if child_messages:
            sections.append(("ChildMessages", _format_task_messages(child_messages)))
        if deps_summary:
            sections.append(("Dependencies", deps_summary))
        if graph_summary:
            sections.append(("GraphContext", graph_summary))
        if note_hits:
            sections.append(("RelevantNotes", _format_notes_summary(note_hits, field_max_chars=note_field_max)))
        if tools:
            sections.append(("Tools", _format_tools_summary(tools)))
        if tool_trace:
            sections.append(("ToolTrace", tool_trace[-4:]))
        if repair_hint:
            sections.append(("Correction", repair_hint))

        user_prompt = build_bounded_prompt(
            sections,
            max_chars=_prompt_budget_for_body(max_prompt_chars, system_prompt),
        )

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

        if parsed.action == "propose" and duplicate_candidate_checker is not None:
            dup_reason = duplicate_candidate_checker(parsed.candidate)
            if dup_reason is not None:
                if step >= max_tool_steps:
                    return (
                        WorkerAction(
                            action="escalate",
                            summary=dup_reason,
                            message=TaskMessageDraft(
                                to="replanner",
                                kind="dead_end",
                                summary=dup_reason,
                            ),
                        ),
                        tool_trace,
                        total_usage,
                    )
                repair_hint = (
                    f"{dup_reason} Do NOT re-propose an already-tested or in-flight candidate; "
                    "run tools to find an UNTESTED candidate or emit action='escalate'."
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
            "output": (
                json.dumps(tool_res.output, ensure_ascii=False, default=str)
                if trace_out_max is None
                else _clip(json.dumps(tool_res.output, ensure_ascii=False, default=str), trace_out_max)
            )
            if tool_res.output is not None
            else None,
            "error": _clip(tool_res.error, 400) if tool_res.error else None,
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
    best_runs: Sequence[RunOutcomeEntry] = (),
    failing_runs: Sequence[RunOutcomeEntry] = (),
    inbox_messages: Sequence[TaskMessage] = (),
    pending_tasks: Sequence[dict[str, Any]] = (),
    trigger: str = "wave_complete",
    guidance: str | None = None,
    tools: Sequence[Tool] = (),
    store: ArtifactStore | None = None,
    run_dir: Path | None = None,
    task_id: str = "replan",
    max_tool_steps: int = 3,
    max_prompt_chars: int | None = DEFAULT_MAX_PROMPT_CHARS,
) -> tuple[ReplanDecision, Usage]:
    """Run an event-driven contrastive Replanner loop over BestRuns, FailingRuns, TaskInbox, and GraphView."""
    tool_map = {t.name: t for t in tools}
    active_store = store if store is not None else ArtifactStore()
    tool_ctx = ToolContext(store=active_store, task_id=task_id, run_dir=run_dir)

    system_prompt = (
        "You are the ARES Replanner (event-driven coordinator). Contrast BestRuns vs FailingRuns across all waves, "
        "read TaskInbox escalations from workers/children, and inspect shared notes (prefer grounded_by_tools=true). "
        "Never re-propose or re-test candidates already listed in FailingRuns/BestRuns. "
        "You may: (1) use action='tool_call' to spot-check directly; "
        "(2) use action='steer' with prune_task_ids=[...] and/or directives=[{\"target_task_id\": ..., \"instruction_delta\": ...}] "
        "to prune dead siblings and steer PendingSiblings mid-wave; "
        "(3) use action='spawn_wave' with tasks=[...] (plus optional prune_task_ids/directives); "
        "(4) use action='propose' with candidate=...; or action='ask_user'|'stop'."
    )

    note_field_max = None if max_prompt_chars is None else max(200, max_prompt_chars // 24)
    dep_out_max = None if max_prompt_chars is None else max(400, min(1400, max_prompt_chars // 10))
    diag_max = None if max_prompt_chars is None else max(200, min(500, max_prompt_chars // 20))

    graph_summary = [
        {
            "id": s.id,
            "state": s.state,
            "status": s.status,
            "depends_on": list(s.depends_on),
            "error": _clip(s.error, 200) if s.error else None,
        }
        for s in graph_view.tasks()[:28]
    ]
    outcomes_summary = {
        k: {
            "status": v.status,
            "output": (
                json.dumps(v.output, ensure_ascii=False, default=str)
                if dep_out_max is None
                else _clip(json.dumps(v.output, ensure_ascii=False, default=str), dep_out_max)
            )
            if v.output is not None
            else None,
            "error": _clip(v.error, 240) if v.error else None,
        }
        for k, v in list(dep_outcomes.items())[:16]
    }

    replan_tool_trace: list[dict[str, Any]] = []
    total_usage = Usage()
    last_err: Exception | None = None
    eff_steps = max(0, max_tool_steps) if tools else 0

    for step in range(eff_steps + 1):
        sections: list[tuple[str, Any]] = [
            ("Problem", _format_problem_summary(spec)),
            ("Trigger", trigger),
        ]
        if best_runs:
            sections.append(("BestRuns", _format_outcome_entries(best_runs, diag_max_chars=diag_max)))
        elif best_verification is not None:
            raw_diag = str(best_verification.diagnostics)
            sections.append(
                (
                    "BestVerification",
                    {
                        "passed": best_verification.passed,
                        "score": best_verification.score,
                        "diagnostics": raw_diag if diag_max is None else _clip(raw_diag, diag_max),
                    },
                )
            )
        if failing_runs:
            sections.append(("FailingRuns", _format_outcome_entries(failing_runs, diag_max_chars=diag_max)))
        if inbox_messages:
            sections.append(("TaskInbox", _format_task_messages(inbox_messages, summary_max_chars=diag_max)))
        if pending_tasks:
            sections.append(("PendingSiblings", list(pending_tasks)[:16]))
        if outcomes_summary:
            sections.append(("DepOutcomes", outcomes_summary))
        sections.append(("GraphSummary", graph_summary))
        if note_hits:
            sections.append(("NoteHits", _format_notes_summary(note_hits, field_max_chars=note_field_max)))
        if guidance:
            sections.append(("CallerGuidance", guidance))
        if tools:
            sections.append(("AvailableTools", _format_tools_summary(tools)))
        if replan_tool_trace:
            sections.append(("ReplannerToolTrace", replan_tool_trace[-3:]))

        user_prompt = build_bounded_prompt(
            sections,
            max_chars=_prompt_budget_for_body(max_prompt_chars, system_prompt),
        )
        messages = [LLMMessage(role="user", content=user_prompt)]

        parsed: ReplanDecision | None = None
        for attempt in range(2):
            resp = planner_llm.complete(
                messages,
                system=system_prompt,
                response_model=ReplanDecision,
                temperature=0.0,
            )
            total_usage = total_usage.add(_usage_from_llm(resp))
            try:
                cand_parsed = _parse_model_response(
                    resp,
                    ReplanDecision,
                    plain_text_fallback=lambda txt: ReplanDecision(action="propose", candidate=txt),
                )
                assert isinstance(cand_parsed, ReplanDecision)
                parsed = cand_parsed
                break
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
        if parsed is None:
            raise ValueError(f"Replanner failed to emit valid ReplanDecision: {last_err}")

        if parsed.action != "tool_call":
            return parsed, total_usage

        if step >= eff_steps:
            final_msgs = [
                *messages,
                LLMMessage(
                    role="user",
                    content=(
                        "Replanner spot-check tool budget exhausted. Emit a terminal ReplanDecision "
                        "with action='propose', 'spawn_wave', 'steer', or 'stop' (do NOT use action='tool_call')."
                    ),
                ),
            ]
            resp_final = planner_llm.complete(
                final_msgs,
                system=system_prompt,
                response_model=ReplanDecision,
                temperature=0.0,
            )
            total_usage = total_usage.add(_usage_from_llm(resp_final))
            try:
                final_parsed = _parse_model_response(
                    resp_final,
                    ReplanDecision,
                    plain_text_fallback=lambda txt: ReplanDecision(action="propose", candidate=txt),
                )
                assert isinstance(final_parsed, ReplanDecision)
                if final_parsed.action != "tool_call":
                    return final_parsed, total_usage
            except (ValidationError, json.JSONDecodeError, ValueError):
                pass
            return ReplanDecision(action="stop", summary="Replanner tool budget exhausted."), total_usage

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
                tool_res = ToolResult(
                    ok=False,
                    error=f"Tool {tc.name!r} raised {type(exc).__name__}: {exc}",
                )

        replan_tool_trace.append(
            {
                "step": step + 1,
                "tool": tc.name if tc is not None else None,
                "args": tc.args if tc is not None else {},
                "ok": tool_res.ok,
                "output": _clip(json.dumps(tool_res.output, ensure_ascii=False, default=str), dep_out_max)
                if tool_res.output is not None
                else None,
                "error": _clip(tool_res.error, 300) if tool_res.error else None,
                "artifacts": [a.ref_id for a in tool_res.artifacts],
            }
        )

    raise ValueError(f"Replanner failed to emit valid ReplanDecision: {last_err}")
