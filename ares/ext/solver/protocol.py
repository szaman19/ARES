"""Unit-testable L2 Planner/Worker/Replanner schemas, prompt bounds, and L1 graph compilers."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, model_validator

from ares.ext.llm.base import ContextLengthExceededError, LLMClient, LLMMessage, LLMResponse
from ares.ext.memory.base import NoteHit, NoteIndex
from ares.ext.solver.models import ProblemSpec, VerificationResult
from ares.ext.tools.base import Tool, ToolContext, ToolResult
from ares.store import ArtifactStore, TaskProcHandle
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


def _unwrap_json_candidate(candidate: Any) -> Any:
    """Parse stringified JSON object/array candidates into native Python structures."""
    if not isinstance(candidate, str):
        return candidate
    stripped = candidate.strip()
    if (stripped.startswith("{") and stripped.endswith("}")) or (
        stripped.startswith("[") and stripped.endswith("]")
    ):
        try:
            decoded = json.loads(stripped)
        except json.JSONDecodeError:
            return candidate
        if isinstance(decoded, (dict, list)):
            return decoded
    return candidate


def canonical_candidate_key(candidate: Any) -> str:
    """Compute a deterministic canonical key for candidate deduplication across waves."""
    candidate = _unwrap_json_candidate(candidate)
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


class ToolCallSpec(BaseModel):
    """Tool invocation requested by a planner or worker LLM."""

    name: str
    args: dict[str, Any] = Field(default_factory=dict)


class PlannedTask(BaseModel):
    """Single task planned by Planner/Replanner for compilation into L1 TaskSpecs."""

    id: str
    title: str
    instructions: str
    kind: Literal["work", "user_input", "combine"] = "work"
    depends_on: list[str] = Field(default_factory=list)
    tools: list[str] | None = None
    input_request: InputRequestDraft | None = None


class PlanDecision(BaseModel):
    """Initial decomposition emitted by ``plan`` (optionally preceded by planner tool calls)."""

    summary: str = ""
    tasks: list[PlannedTask] = Field(default_factory=list)
    tool_call: ToolCallSpec | None = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_tool_call(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        copied = dict(data)
        if copied.get("tool_call") is None and copied.get("name") and (
            "args" in copied or "arguments" in copied
        ):
            raw_args = copied.get("args") if "args" in copied else copied.get("arguments")
            copied["tool_call"] = {
                "name": str(copied["name"]),
                "args": dict(raw_args) if isinstance(raw_args, dict) else {},
            }
        return copied


class SubtaskDraft(BaseModel):
    """Local prerequisite or child task emitted by a worker."""

    id: str | None = None
    title: str
    instructions: str
    kind: Literal["work", "user_input"] = "work"
    depends_on: list[str] = Field(default_factory=list)
    tools: list[str] | None = None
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
        if "candidate" in copied and copied["candidate"] is not None:
            copied["candidate"] = _unwrap_json_candidate(copied["candidate"])
        if copied.get("action") is None:
            if copied.get("tool_call") is not None:
                copied["action"] = "tool_call"
            elif copied.get("tool_name") or (
                copied.get("name") and ("args" in copied or "tool_args" in copied or "arguments" in copied)
            ):
                tname = copied.get("tool_name") or copied.get("name")
                targs = copied.get("tool_args") if "tool_args" in copied else (copied.get("args") or copied.get("arguments") or {})
                copied["action"] = "tool_call"
                copied["tool_call"] = {"name": str(tname), "args": dict(targs) if isinstance(targs, dict) else {}}
            elif copied.get("candidate") is not None:
                copied["action"] = "propose"
            elif copied.get("subtask") is not None:
                copied["action"] = "enqueue_subtask"
            elif copied.get("message") is not None:
                copied["action"] = "escalate"
            elif copied.get("input_request") is not None or "request_id" in copied or "prompt" in copied:
                copied["action"] = "ask_user"
            elif copied.get("error") is not None:
                copied["action"] = "fail"
            elif copied.get("remove_dep_id") is not None:
                copied["action"] = "drop_dep"
            elif copied.get("note") is not None:
                copied["action"] = "note_only"
            elif not copied or any(k not in cls.model_fields for k in copied):
                raise ValueError("Missing required 'action' field on WorkerAction with unrecognized keys.")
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

    @model_validator(mode="before")
    @classmethod
    def _normalize_candidate_field(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        copied = dict(data)
        if "candidate" in copied and copied["candidate"] is not None:
            copied["candidate"] = _unwrap_json_candidate(copied["candidate"])
        if copied.get("action") is None:
            if "instructions" in copied and not copied.get("tasks"):
                task_payload = {
                    k: copied[k]
                    for k in ("id", "title", "instructions", "kind", "depends_on", "input_request")
                    if k in copied
                }
                task_payload.setdefault("id", "task_1")
                task_payload.setdefault("title", "Task")
                return {
                    "action": "spawn_wave",
                    "summary": str(copied.get("title") or copied.get("summary") or "Spawned task"),
                    "tasks": [task_payload],
                }
            if copied.get("tasks"):
                copied["action"] = "spawn_wave"
            elif copied.get("tool_call") is not None:
                copied["action"] = "tool_call"
            elif copied.get("name") and ("args" in copied or "arguments" in copied):
                raw_args = copied.get("args") if "args" in copied else copied.get("arguments")
                copied["action"] = "tool_call"
                copied["tool_call"] = {
                    "name": str(copied["name"]),
                    "args": dict(raw_args) if isinstance(raw_args, dict) else {},
                }
            elif copied.get("candidate") is not None:
                copied["action"] = "propose"
            elif copied.get("directives") or copied.get("prune_task_ids"):
                copied["action"] = "steer"
            elif copied.get("input_request") is not None:
                copied["action"] = "ask_user"
            elif copied.get("error") is not None:
                copied["action"] = "fail"
            elif not copied or any(k not in cls.model_fields for k in copied):
                raise ValueError("Missing required 'action' field on ReplanDecision with unrecognized keys.")
        return copied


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


def _format_tools_summary(tools: Sequence[Tool], *, limit: int = 24) -> list[dict[str, Any]]:
    return [
        {
            "name": t.name,
            "description": _clip(t.description, 160),
            "parameters_schema": t.parameters_schema,
        }
        for t in tools[:limit]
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
            task_input: dict[str, Any] = {
                "title": pt.title,
                "instructions": pt.instructions,
                "kind": pt.kind,
            }
            if pt.tools is not None:
                task_input["tools"] = list(pt.tools)
            specs.append(
                TaskSpec(
                    id=tid,
                    state="execute_task",
                    depends_on=resolved_deps,
                    on_dep_failure="deliver" if pt.kind == "combine" else "fail",
                    input=task_input,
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


def _complete_with_context_retry(
    llm: LLMClient,
    *,
    sections: Sequence[tuple[str, Any]],
    system_prompt: str,
    response_model: type[Any],
    base_max_chars: int | None,
    extra_messages: Sequence[LLMMessage] = (),
    suffix_text: str = "",
    temperature: float = 0.0,
) -> tuple[LLMResponse, str]:
    """Call ``llm.complete`` and progressively compact prompt sections on ContextLengthExceededError."""
    ratios = (1.0, 0.60, 0.38, 0.22)
    last_exc: ContextLengthExceededError | None = None
    last_prompt_len = 0

    for attempt_idx, ratio in enumerate(ratios):
        if attempt_idx == 0:
            body_budget = _prompt_budget_for_body(base_max_chars, system_prompt)
            if body_budget is not None and suffix_text:
                body_budget = max(200, body_budget - len(suffix_text) - 2)
        else:
            ref_len = max(2000, last_prompt_len)
            body_budget = max(1200, int(ref_len * ratio))
            if base_max_chars is not None:
                body_budget = min(body_budget, max(1200, int((_prompt_budget_for_body(base_max_chars, system_prompt) or ref_len) * ratio)))

        prompt_body = build_bounded_prompt(sections, max_chars=body_budget)
        cur_suffix = suffix_text
        if attempt_idx > 0 and cur_suffix and len(cur_suffix) > max(400, (body_budget or 2000) // 3):
            cur_suffix = _clip(cur_suffix, max(400, (body_budget or 2000) // 3))
        user_content = f"{prompt_body}{cur_suffix}" if cur_suffix else prompt_body
        last_prompt_len = len(user_content)

        if attempt_idx == 0:
            cur_extra = list(extra_messages)
        else:
            extra_clip = max(400, (body_budget or 1600) // 4)
            cur_extra = [
                LLMMessage(role=m.role, content=_clip(m.content, extra_clip))
                for m in extra_messages
            ]

        msgs = [LLMMessage(role="user", content=user_content), *cur_extra]
        try:
            resp = llm.complete(
                msgs,
                system=system_prompt,
                response_model=response_model,
                temperature=temperature,
            )
            return resp, user_content
        except ContextLengthExceededError as exc:
            last_exc = exc

    assert last_exc is not None
    raise last_exc


def _compact_dep_output(
    output: Any,
    *,
    max_chars: int | None,
    proc_enabled: bool,
) -> str | None:
    if output is None:
        return None
    val = output
    if proc_enabled and isinstance(output, dict) and "tool_evidence" in output:
        val = dict(output)
        ev = val.get("tool_evidence")
        ev_len = len(ev) if isinstance(ev, list) else 1
        val["tool_evidence"] = f"[{ev_len} tool steps in ProcStore; inspect via proc_read/proc_ask]"
    serialized = json.dumps(val, ensure_ascii=False, default=str)
    if proc_enabled:
        cap = 1200 if max_chars is None else min(max_chars, 1200)
        return _clip(serialized, cap)
    return serialized if max_chars is None else _clip(serialized, max_chars)


def run_plan_step(
    planner_llm: LLMClient,
    spec: ProblemSpec,
    *,
    tools: Sequence[Tool] = (),
    note_hits: Sequence[NoteHit] = (),
    max_prompt_chars: int | None = DEFAULT_MAX_PROMPT_CHARS,
    planner_tools: Sequence[Tool] = (),
    store: ArtifactStore | None = None,
    run_dir: Path | None = None,
    task_id: str = "plan_1",
    max_tool_steps: int = 3,
    proc: TaskProcHandle | None = None,
    tool_executor: Callable[[str, dict[str, Any], ToolContext], tuple[ToolResult, bool]] | None = None,
    tools_provider: Callable[[], Sequence[Tool]] | None = None,
) -> tuple[PlanDecision, Usage]:
    """Run Planner LLM call(s) and return a validated ``PlanDecision`` + ``Usage``."""
    base_system_prompt = (
        "You are the ARES Planner. Decompose the goal into a concise, acyclic task DAG "
        "as JSON matching PlanDecision: {\"summary\": str, \"tasks\": [{\"id\": str, "
        "\"title\": str, \"instructions\": str, \"kind\": \"work\"|\"user_input\"|\"combine\", "
        "\"depends_on\": [str]}]}. Keep task IDs short ASCII identifiers."
    )
    has_planner_tools = bool(planner_tools)
    if has_planner_tools:
        system_prompt = (
            f"{base_system_prompt} "
            "If workers need a reusable deterministic Python tool, call register_tool first by returning "
            "{\"summary\": str, \"tool_call\": {\"name\": \"register_tool\", \"args\": {...}}, \"tasks\": []}. "
            "You may also set optional \"tools\": [str] on each task to scope which tools that worker sees."
        )
    else:
        system_prompt = base_system_prompt

    note_limit = None if max_prompt_chars is None else max(200, max_prompt_chars // 24)
    dep_out_max = None if max_prompt_chars is None else max(400, min(1400, max_prompt_chars // 10))
    active_store = store if store is not None else ArtifactStore()
    tool_ctx = ToolContext(store=active_store, task_id=task_id, run_dir=run_dir)
    plan_tool_trace: list[dict[str, Any]] = []
    total_usage = Usage()
    last_err: Exception | None = None
    eff_steps = max(0, max_tool_steps) if has_planner_tools else 0
    prompt_saved = False

    def _current_tools() -> list[Tool]:
        if tools_provider is not None:
            raw = list(tools_provider())
        else:
            raw = [*tools, *planner_tools]
        dedup: list[Tool] = []
        seen: set[str] = set()
        for t in raw:
            if t.name not in seen:
                seen.add(t.name)
                dedup.append(t)
        return dedup

    for step in range(eff_steps + 1):
        current_tools = _current_tools()
        tool_map = {t.name: t for t in current_tools}
        sections: list[tuple[str, Any]] = [
            ("Problem", _format_problem_summary(spec)),
            ("AvailableTools", _format_tools_summary(current_tools)),
        ]
        if note_hits:
            sections.append(("RelevantNotes", _format_notes_summary(note_hits, field_max_chars=note_limit)))
        if plan_tool_trace:
            sections.append(("PlannerToolTrace", plan_tool_trace[-4:]))

        if proc is not None and not prompt_saved:
            initial_prompt = build_bounded_prompt(
                sections,
                max_chars=_prompt_budget_for_body(max_prompt_chars, system_prompt),
            )
            pfname = f"prompt_a{proc.attempt}.md"
            proc.write_text(pfname, f"# SYSTEM\n{system_prompt}\n\n# USER\n{initial_prompt}\n")
            proc.append("prompt_written", {"file": pfname})
            prompt_saved = True

        extra_messages: list[LLMMessage] = []
        parsed: PlanDecision | None = None
        for attempt in range(2):
            resp, _ = _complete_with_context_retry(
                planner_llm,
                sections=sections,
                system_prompt=system_prompt,
                response_model=PlanDecision,
                base_max_chars=max_prompt_chars,
                extra_messages=extra_messages,
                temperature=0.0,
            )
            total_usage = total_usage.add(_usage_from_llm(resp))
            try:
                cand = _parse_model_response(
                    resp,
                    PlanDecision,
                    plain_text_fallback=lambda txt: PlanDecision(summary=str(txt or "")),
                )
                assert isinstance(cand, PlanDecision)
                _record_proc_llm_step(
                    proc,
                    step_label=f"{step + 1}.{attempt + 1}" if has_planner_tools else attempt + 1,
                    resp=resp,
                    parsed_action="tool_call" if (cand.tool_call is not None and not cand.tasks) else "plan",
                    thought=cand.summary,
                    tool_name=cand.tool_call.name if cand.tool_call is not None else None,
                    tool_args=cand.tool_call.args if cand.tool_call is not None else None,
                )
                parsed = cand
                break
            except (ValidationError, json.JSONDecodeError, ValueError) as exc:
                last_err = exc
                _record_proc_llm_step(
                    proc,
                    step_label=f"{step + 1}.{attempt + 1}" if has_planner_tools else attempt + 1,
                    resp=resp,
                    parsed_action="parse_error",
                    thought=str(exc),
                )
                if attempt == 0:
                    extra_messages = [
                        LLMMessage(role="assistant", content=_clip(resp.text or "", 400)),
                        LLMMessage(
                            role="user",
                            content=f"Invalid PlanDecision JSON ({exc}). Return ONLY valid JSON.",
                        ),
                    ]
        if parsed is None:
            raise ValueError(f"Planner failed to emit valid PlanDecision: {last_err}")

        if not has_planner_tools or parsed.tool_call is None or parsed.tasks:
            return parsed, total_usage

        if step >= eff_steps:
            resp_final, _ = _complete_with_context_retry(
                planner_llm,
                sections=sections,
                system_prompt=system_prompt,
                response_model=PlanDecision,
                base_max_chars=max_prompt_chars,
                extra_messages=[
                    LLMMessage(
                        role="user",
                        content="Planner tool budget exhausted. Emit PlanDecision with non-empty `tasks` and no `tool_call`.",
                    )
                ],
                temperature=0.0,
            )
            total_usage = total_usage.add(_usage_from_llm(resp_final))
            try:
                final_parsed = _parse_model_response(
                    resp_final,
                    PlanDecision,
                    plain_text_fallback=lambda txt: PlanDecision(summary=str(txt or "")),
                )
                assert isinstance(final_parsed, PlanDecision)
                return final_parsed, total_usage
            except (ValidationError, json.JSONDecodeError, ValueError):
                return PlanDecision(summary=parsed.summary or "Planner tool budget exhausted."), total_usage

        tc = parsed.tool_call
        tname = tc.name
        targs = dict(tc.args)
        if tname not in tool_map:
            tool_res = ToolResult(
                ok=False,
                error=f"Unknown planner tool {tname!r}; available: {sorted(tool_map.keys())}",
            )
            from_cache = False
        elif tool_executor is not None:
            tool_res, from_cache = tool_executor(tname, targs, tool_ctx)
        else:
            try:
                tool_res, from_cache = tool_map[tname].execute(targs, tool_ctx), False
            except Exception as exc:  # noqa: BLE001
                tool_res = ToolResult(ok=False, error=f"Tool {tname!r} raised {type(exc).__name__}: {exc}")
                from_cache = False

        _record_proc_tool_result(
            proc,
            step_num=step + 1,
            tool_name=tname,
            tool_args=targs,
            tool_res=tool_res,
            cached=from_cache,
        )
        plan_tool_trace.append(
            {
                "step": step + 1,
                "tool": tname,
                "args": targs,
                "ok": tool_res.ok,
                "output": _clip(json.dumps(tool_res.output, ensure_ascii=False, default=str), dep_out_max)
                if tool_res.output is not None
                else None,
                "error": _clip(tool_res.error, 400) if tool_res.error else None,
                "artifacts": [a.ref_id for a in tool_res.artifacts],
            }
        )

    raise ValueError(f"Planner failed to emit valid PlanDecision: {last_err}")


def _safe_proc_file_token(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", name or "tool")
    cleaned = cleaned.lstrip(".")[:40]
    return cleaned or "tool"


def _record_proc_llm_step(
    proc: TaskProcHandle | None,
    *,
    step_label: Any,
    resp: LLMResponse,
    parsed_action: str | None,
    thought: str | None = None,
    tool_name: str | None = None,
    tool_args: dict[str, Any] | None = None,
) -> None:
    if proc is None:
        return
    raw_text = resp.text or ""
    file_name: str | None = None
    file_text: str | None = None
    inline_text: str | None = raw_text
    if len(raw_text) > 4000:
        file_name = f"a{proc.attempt}_step_{_safe_proc_file_token(str(step_label))}_llm.txt"
        file_text = raw_text
        inline_text = raw_text[:1000] + "...[see file_ref]"
    proc.append(
        "llm_step",
        {
            "step": step_label,
            "raw_text": inline_text,
            "parsed_action": parsed_action,
            "thought": _clip(thought, 500) if thought else None,
            "tool_name": tool_name,
            "tool_args": tool_args,
        },
        file_name=file_name,
        file_text=file_text,
    )


def _record_proc_tool_result(
    proc: TaskProcHandle | None,
    *,
    step_num: int,
    tool_name: str | None,
    tool_args: dict[str, Any],
    tool_res: ToolResult,
    cached: bool = False,
) -> None:
    if proc is None:
        return
    serialized = (
        json.dumps(tool_res.output, ensure_ascii=False, default=str)
        if tool_res.output is not None
        else None
    )
    file_name: str | None = None
    file_text: str | None = None
    inline_output: Any = tool_res.output
    preview: str | None = None
    if serialized is not None and len(serialized) > 1500:
        safe_tool = _safe_proc_file_token(tool_name or "tool")
        file_name = f"a{proc.attempt}_step_{step_num:02d}_{safe_tool}.json"
        file_text = serialized
        inline_output = None
        preview = _clip(serialized, 500)
    proc.append(
        "tool_result",
        {
            "step": step_num,
            "tool": tool_name,
            "args": tool_args,
            "ok": tool_res.ok,
            "cached": cached,
            "output": inline_output,
            "preview": preview,
            "error": _clip(tool_res.error, 400) if tool_res.error else None,
            "artifacts": [a.ref_id for a in tool_res.artifacts],
        },
        file_name=file_name,
        file_text=file_text,
    )


def _build_frontier_graph_context(
    graph_view: GraphView,
    *,
    proc_mode: str = "guided",
    active_limit: int = 16,
    wave_spine_limit: int = 6,
) -> dict[str, Any]:
    """Build an O(1) newest-first ActiveFrontier + compact WaveSpine summary."""
    all_tasks = graph_view.tasks()
    non_terminal_statuses = {"pending", "running", "waiting", "suspended"}

    non_terminal = [
        s for s in reversed(all_tasks) if s.status in non_terminal_statuses
    ]
    newest_terminal = [
        s for s in reversed(all_tasks) if s.status not in non_terminal_statuses
    ]

    frontier_nodes: list[Any] = []
    seen_ids: set[str] = set()
    for s in non_terminal[:24]:
        seen_ids.add(s.id)
        frontier_nodes.append(s)
    for s in newest_terminal:
        if len(frontier_nodes) >= active_limit + len(non_terminal[:8]):
            break
        if s.id not in seen_ids:
            seen_ids.add(s.id)
            frontier_nodes.append(s)

    active_frontier = [
        {
            "id": s.id,
            "state": s.state,
            "status": s.status,
            "depends_on": list(s.depends_on),
            "error": _clip(s.error, 200) if s.error else None,
        }
        for s in frontier_nodes
    ]

    # Build compact WaveSpine buckets over historical tasks (grouped in slices of 8 tasks)
    bucket_size = 8
    wave_spine: list[dict[str, Any]] = []
    if all_tasks:
        buckets = [
            all_tasks[i : i + bucket_size]
            for i in range(0, len(all_tasks), bucket_size)
        ]
        for idx_b, chunk in enumerate(buckets[-wave_spine_limit:], start=max(1, len(buckets) - wave_spine_limit + 1)):
            wave_spine.append(
                {
                    "segment": idx_b,
                    "count": len(chunk),
                    "done": sum(1 for s in chunk if s.status == "done"),
                    "failed": sum(1 for s in chunk if s.status == "failed"),
                    "cancelled": sum(1 for s in chunk if s.status == "cancelled"),
                    "active": sum(1 for s in chunk if s.status in non_terminal_statuses),
                    "sample_task_ids": [s.id for s in chunk],
                }
            )

    if proc_mode == "fs":
        hint = (
            "Full history is recorded in /proc/<task_id>. Use proc_ls(path), proc_grep(pattern), "
            "proc_read_lines(path), or proc_ask(queries=[...]) to inspect any active or archived task."
        )
    elif proc_mode == "guided":
        hint = (
            "Full history is recorded in ProcStore. Use proc_search(query), proc_read(task_id, section), "
            "or parallel proc_ask(queries=[{'task_id': ..., 'question': ...}]) to inspect any archived or active task."
        )
    else:
        hint = ""

    out: dict[str, Any] = {
        "total_tasks": len(all_tasks),
        "archived_task_count": max(0, len(all_tasks) - len(active_frontier)),
        "active_frontier": active_frontier,
        "wave_spine": wave_spine,
    }
    if hint:
        out["introspection_hint"] = hint
    return out


class _RequestToolDescriptor:
    """Prompt-only Tool descriptor for worker on-demand `request_tool(name)` binding."""

    name: str = "request_tool"
    description: str = (
        "Bind an existing tool listed in OtherAvailableTools by name so you can call it in your next step."
    )
    parameters_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "Exact tool name from OtherAvailableTools."},
        },
        "required": ["name"],
    }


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
    proc: TaskProcHandle | None = None,
    tool_executor: Callable[[str, dict[str, Any], ToolContext], tuple[ToolResult, bool]] | None = None,
    unassigned_tool_catalog: Sequence[dict[str, str]] = (),
    request_tool_fn: Callable[[str], Tool | None] | None = None,
) -> tuple[WorkerAction, list[dict[str, Any]], Usage]:
    """Run a bounded single-task worker loop supporting tool calls inside an ARES task frame."""
    active_tools: list[Tool] = list(tools)
    tool_map: dict[str, Tool] = {t.name: t for t in active_tools}
    remaining_catalog: list[dict[str, str]] = [
        dict(entry) for entry in unassigned_tool_catalog if entry.get("name") not in tool_map
    ]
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
    prompt_saved = False
    seen_local_calls: dict[str, int] = {}

    def _run_tool(tname: str, targs: dict[str, Any]) -> tuple[ToolResult, bool]:
        nonlocal remaining_catalog
        if tname == "request_tool" and request_tool_fn is not None:
            target_name = str(targs.get("name") or "").strip()
            if not target_name:
                return ToolResult(ok=False, error="name is required for request_tool."), False
            if target_name in tool_map:
                existing = tool_map[target_name]
                return (
                    ToolResult(
                        ok=True,
                        output={
                            "bound": True,
                            "already_bound": True,
                            "name": existing.name,
                            "description": existing.description,
                            "parameters_schema": existing.parameters_schema,
                        },
                    ),
                    False,
                )
            bound = request_tool_fn(target_name)
            if bound is not None:
                active_tools.append(bound)
                tool_map[bound.name] = bound
                remaining_catalog = [
                    c for c in remaining_catalog if c.get("name") != bound.name
                ]
                return (
                    ToolResult(
                        ok=True,
                        output={
                            "bound": True,
                            "name": bound.name,
                            "description": bound.description,
                            "parameters_schema": bound.parameters_schema,
                        },
                    ),
                    False,
                )
            avail = [c.get("name") for c in remaining_catalog]
            return (
                ToolResult(
                    ok=False,
                    error=(
                        f"Tool {target_name!r} is not registered. Available to request: {avail}. "
                        "If you need a new tool synthesized, emit action='escalate' with kind='blocked' "
                        "describing the tool you need."
                    ),
                ),
                False,
            )

        if tname not in tool_map:
            return (
                ToolResult(
                    ok=False,
                    error=f"Unknown tool {tname!r}; available: {sorted(tool_map.keys())}",
                ),
                False,
            )
        if tool_executor is not None:
            return tool_executor(tname, targs, tool_ctx)
        try:
            return tool_map[tname].execute(targs, tool_ctx), False
        except Exception as exc:  # noqa: BLE001
            return (
                ToolResult(ok=False, error=f"Tool {tname!r} raised {type(exc).__name__}: {exc}"),
                False,
            )

    def _graceful_handoff(reason: str) -> WorkerAction:
        trace_digest = ", ".join(
            f"{t.get('tool')}(ok={t.get('ok')})" for t in tool_trace[-6:]
        )
        msg = f"{reason} Executed tools: [{trace_digest}]." if trace_digest else reason
        return WorkerAction(
            action="escalate",
            summary=msg[:400],
            message=TaskMessageDraft(
                to="replanner",
                kind="request_steering",
                summary=msg[:400],
            ),
        )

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
        tools_for_prompt: list[Any] = list(active_tools)
        if request_tool_fn is not None and remaining_catalog:
            tools_for_prompt.append(_RequestToolDescriptor())
        if tools_for_prompt:
            sections.append(("Tools", _format_tools_summary(tools_for_prompt)))
        if request_tool_fn is not None and remaining_catalog:
            sections.append(("OtherAvailableTools", remaining_catalog[:16]))
        if tool_trace:
            sections.append(("ToolTrace", tool_trace[-4:]))
        if repair_hint:
            sections.append(("Correction", repair_hint))

        if proc is not None and not prompt_saved:
            initial_prompt = build_bounded_prompt(
                sections,
                max_chars=_prompt_budget_for_body(max_prompt_chars, system_prompt),
            )
            prompt_fname = f"prompt_a{proc.attempt}.md"
            proc.write_text(prompt_fname, f"# SYSTEM\n{system_prompt}\n\n# USER\n{initial_prompt}\n")
            proc.append("prompt_written", {"file": prompt_fname})
            prompt_saved = True

        resp, user_prompt = _complete_with_context_retry(
            worker_llm,
            sections=sections,
            system_prompt=system_prompt,
            response_model=WorkerAction,
            base_max_chars=max_prompt_chars,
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
            _record_proc_llm_step(
                proc,
                step_label=step + 1,
                resp=resp,
                parsed_action="parse_error",
                thought=str(exc),
            )
            repair_hint = f"Previous response was invalid JSON/schema ({exc}). Emit valid WorkerAction JSON."
            if step >= max_tool_steps:
                if tool_trace:
                    return _graceful_handoff(f"Worker output malformed at final step ({exc})."), tool_trace, total_usage
                return (
                    WorkerAction(action="fail", error=f"Worker returned invalid output: {exc}"),
                    tool_trace,
                    total_usage,
                )
            continue

        _record_proc_llm_step(
            proc,
            step_label=step + 1,
            resp=resp,
            parsed_action=parsed.action,
            thought=parsed.summary,
            tool_name=parsed.tool_call.name if parsed.tool_call is not None else None,
            tool_args=parsed.tool_call.args if parsed.tool_call is not None else None,
        )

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
            # Forced terminal final-turn handoff before escalating/preserving gathered evidence
            handoff_suffix = (
                "\n\nFINAL TURN (Tool step budget exhausted): You MUST NOT call another tool. "
                "Emit JSON with action='propose', 'escalate', 'ask_user', 'enqueue_subtask', "
                "'drop_dep', or 'note_only' synthesizing your concrete evidence."
            )
            resp_final, _ = _complete_with_context_retry(
                worker_llm,
                sections=sections,
                system_prompt=system_prompt,
                response_model=WorkerAction,
                base_max_chars=max_prompt_chars,
                suffix_text=handoff_suffix,
                temperature=0.0,
            )
            total_usage = total_usage.add(_usage_from_llm(resp_final))
            try:
                final_parsed = _parse_model_response(
                    resp_final,
                    WorkerAction,
                    plain_text_fallback=lambda txt: WorkerAction(action="propose", candidate=txt),
                )
                assert isinstance(final_parsed, WorkerAction)
                _record_proc_llm_step(
                    proc,
                    step_label="final_handoff",
                    resp=resp_final,
                    parsed_action=final_parsed.action,
                    thought=final_parsed.summary,
                )
                if final_parsed.action == "propose" and duplicate_candidate_checker is not None:
                    dup_reason = duplicate_candidate_checker(final_parsed.candidate)
                    if dup_reason is not None:
                        return (
                            WorkerAction(
                                action="escalate",
                                summary=dup_reason,
                                message=TaskMessageDraft(to="replanner", kind="dead_end", summary=dup_reason),
                            ),
                            tool_trace,
                            total_usage,
                        )
                if final_parsed.action != "tool_call":
                    return final_parsed, tool_trace, total_usage
            except (ValidationError, json.JSONDecodeError, ValueError) as exc:
                _record_proc_llm_step(
                    proc,
                    step_label="final_handoff",
                    resp=resp_final,
                    parsed_action="parse_error",
                    thought=str(exc),
                )
            return _graceful_handoff(
                f"Worker reached max_tool_steps={max_tool_steps} without terminal action."
            ), tool_trace, total_usage

        tc = parsed.tool_call
        tname = tc.name if tc is not None else "<missing>"
        targs = dict(tc.args) if tc is not None else {}
        call_sig = f"{tname}:{json.dumps(targs, sort_keys=True, ensure_ascii=False, default=str)}"
        prev_repeat_step = seen_local_calls.get(call_sig)
        if prev_repeat_step is None:
            seen_local_calls[call_sig] = step + 1
        tool_res, from_cache = _run_tool(tname, targs)
        _record_proc_tool_result(
            proc,
            step_num=step + 1,
            tool_name=tname,
            tool_args=targs,
            tool_res=tool_res,
            cached=from_cache,
        )

        trace_entry = {
            "step": step + 1,
            "tool": tc.name if tc is not None else None,
            "args": targs,
            "ok": tool_res.ok,
            "cached": from_cache,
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
        if prev_repeat_step is not None:
            trace_entry["repeat_warning"] = f"Duplicate of step {prev_repeat_step}"
            repair_hint = (
                f"You ALREADY called {tname} with identical arguments in step {prev_repeat_step} and received the same result. "
                "Do NOT call it again; use different arguments/tools, propose a candidate, or emit action='escalate'."
            )
        tool_trace.append(trace_entry)

    return _graceful_handoff("Worker tool loop terminated after reaching step limit."), tool_trace, total_usage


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
    duplicate_candidate_checker: Callable[[Any], str | None] | None = None,
    proc: TaskProcHandle | None = None,
    tool_executor: Callable[[str, dict[str, Any], ToolContext], tuple[ToolResult, bool]] | None = None,
    tested_candidate_keys: Sequence[str] = (),
    proc_interface: str = "guided",
    tools_provider: Callable[[], Sequence[Tool]] | None = None,
    allow_tool_synthesis: bool = False,
) -> tuple[ReplanDecision, Usage]:
    """Run an event-driven contrastive Replanner loop over FrontierGraph, ProcStore tools, BestRuns, FailingRuns, and TaskInbox."""
    def _current_tools() -> list[Tool]:
        return list(tools_provider()) if tools_provider is not None else list(tools)

    active_store = store if store is not None else ArtifactStore()
    tool_ctx = ToolContext(store=active_store, task_id=task_id, run_dir=run_dir)

    initial_tools = _current_tools()
    has_proc_tools = proc_interface != "off" and any(t.name.startswith("proc_") for t in initial_tools)
    proc_hint = ""
    verify_stop_hint = ""
    if proc_interface == "guided" and has_proc_tools:
        proc_hint = (
            "Use proc_search/proc_read/proc_ask via action='tool_call' to inspect earlier or active tasks' raw reasoning and tool outputs when diagnosing failures or synthesizing follow-ups. "
        )
    elif proc_interface == "fs" and has_proc_tools:
        proc_hint = (
            "Use proc_ls/proc_grep/proc_read_lines/proc_ask via action='tool_call' to inspect /proc/<task_id> records across all waves before deciding. "
        )
    if has_proc_tools:
        verify_stop_hint = (
            "Never emit action='stop' based solely on an unverified worker claim that the problem is infeasible or impossible "
            "while problem budget remains; first inspect that worker's raw tool calls/outputs with proc_ask or proc_read "
            "(or proc_grep) to verify whether the worker misread tool results. "
        )
    synth_hint = (
        "Use register_tool via action='tool_call' to synthesize and smoke-test a reusable Python tool (`def run(args, context): ...`) "
        "when workers need one, and optionally set tasks[].tools=[...] to scope each worker's tools. "
        if allow_tool_synthesis
        else ""
    )

    system_prompt = (
        "You are the ARES Replanner (event-driven coordinator). Contrast BestRuns vs FailingRuns across all waves, "
        "read TaskInbox escalations from workers/children, and inspect shared notes (prefer grounded_by_tools=true). "
        f"{proc_hint}"
        f"{verify_stop_hint}"
        f"{synth_hint}"
        "Never re-propose or re-test candidates already listed in FailingRuns/BestRuns/TestedCandidates. "
        "If FailingRuns/DepOutcomes indicate an exhausted or unrecoverable problem resource budget, emit action='stop' immediately. "
        "You may: (1) use action='tool_call' to spot-check or introspect tasks directly; "
        "(2) use action='steer' with prune_task_ids=[...] and/or directives=[{\"target_task_id\": ..., \"instruction_delta\": ...}] "
        "to prune dead siblings and steer PendingSiblings mid-wave; "
        "(3) use action='spawn_wave' with tasks=[...] (plus optional prune_task_ids/directives); "
        "(4) use action='propose' with candidate=...; or action='ask_user'|'stop'."
    )

    note_field_max = None if max_prompt_chars is None else max(200, max_prompt_chars // 24)
    dep_out_max = None if max_prompt_chars is None else max(400, min(1400, max_prompt_chars // 10))
    diag_max = None if max_prompt_chars is None else max(200, min(500, max_prompt_chars // 20))

    frontier_graph = _build_frontier_graph_context(graph_view, proc_mode=proc_interface)
    proc_enabled = proc_interface != "off"
    outcomes_summary = {
        k: {
            "status": v.status,
            "output": _compact_dep_output(
                v.output,
                max_chars=dep_out_max,
                proc_enabled=proc_enabled,
            ),
            "error": _clip(v.error, 240) if v.error else None,
        }
        for k, v in list(dep_outcomes.items())[:16]
    }
    tested_keys_list = sorted(set(tested_candidate_keys))

    replan_tool_trace: list[dict[str, Any]] = []
    total_usage = Usage()
    last_err: Exception | None = None
    eff_steps = max(0, max_tool_steps) if initial_tools else 0
    prompt_saved = False

    def _run_replan_tool(tname: str, targs: dict[str, Any], cur_map: dict[str, Tool]) -> tuple[ToolResult, bool]:
        if tname not in cur_map:
            return (
                ToolResult(
                    ok=False,
                    error=f"Unknown tool {tname!r}; available: {sorted(cur_map.keys())}",
                ),
                False,
            )
        if tool_executor is not None and not tname.startswith("proc_"):
            return tool_executor(tname, targs, tool_ctx)
        try:
            return cur_map[tname].execute(targs, tool_ctx), False
        except Exception as exc:  # noqa: BLE001
            return (
                ToolResult(ok=False, error=f"Tool {tname!r} raised {type(exc).__name__}: {exc}"),
                False,
            )

    for step in range(eff_steps + 1):
        current_tools = _current_tools()
        tool_map = {t.name: t for t in current_tools}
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
        if tested_keys_list:
            sections.append(
                (
                    "TestedCandidates",
                    {
                        "total": len(tested_keys_list),
                        "keys": tested_keys_list[:60],
                        "truncated": len(tested_keys_list) > 60,
                    },
                )
            )
        if inbox_messages:
            sections.append(("TaskInbox", _format_task_messages(inbox_messages, summary_max_chars=diag_max)))
        if pending_tasks:
            sections.append(("PendingSiblings", list(pending_tasks)[:16]))
        if outcomes_summary:
            sections.append(("DepOutcomes", outcomes_summary))
        sections.append(("FrontierGraph", frontier_graph))
        if note_hits:
            sections.append(("NoteHits", _format_notes_summary(note_hits, field_max_chars=note_field_max)))
        if guidance:
            sections.append(("CallerGuidance", guidance))
        if current_tools:
            sections.append(("AvailableTools", _format_tools_summary(current_tools)))
        if replan_tool_trace:
            sections.append(("ReplannerToolTrace", replan_tool_trace[-4:]))

        if proc is not None and not prompt_saved:
            initial_prompt = build_bounded_prompt(
                sections,
                max_chars=_prompt_budget_for_body(max_prompt_chars, system_prompt),
            )
            pfname = f"prompt_a{proc.attempt}.md"
            proc.write_text(pfname, f"# SYSTEM\n{system_prompt}\n\n# USER\n{initial_prompt}\n")
            proc.append("prompt_written", {"file": pfname})
            prompt_saved = True

        extra_messages: list[LLMMessage] = []
        parsed: ReplanDecision | None = None
        for attempt in range(2):
            resp, _ = _complete_with_context_retry(
                planner_llm,
                sections=sections,
                system_prompt=system_prompt,
                response_model=ReplanDecision,
                base_max_chars=max_prompt_chars,
                extra_messages=extra_messages,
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
                _record_proc_llm_step(
                    proc,
                    step_label=f"{step + 1}.{attempt + 1}",
                    resp=resp,
                    parsed_action=cand_parsed.action,
                    thought=cand_parsed.summary,
                    tool_name=cand_parsed.tool_call.name if cand_parsed.tool_call is not None else None,
                    tool_args=cand_parsed.tool_call.args if cand_parsed.tool_call is not None else None,
                )
                if cand_parsed.action == "propose" and duplicate_candidate_checker is not None:
                    dup_reason = duplicate_candidate_checker(cand_parsed.candidate)
                    if dup_reason is not None:
                        if attempt == 0:
                            extra_messages = [
                                LLMMessage(role="assistant", content=_clip(resp.text or "", 400)),
                                LLMMessage(
                                    role="user",
                                    content=(
                                        f"{dup_reason} Do NOT re-propose an already-tested candidate; "
                                        "choose action='spawn_wave' with an UNTESTED approach, action='tool_call', or action='stop'."
                                    ),
                                ),
                            ]
                            continue
                        parsed = ReplanDecision(action="stop", summary=dup_reason)
                        break
                parsed = cand_parsed
                break
            except (ValidationError, json.JSONDecodeError, ValueError) as exc:
                last_err = exc
                _record_proc_llm_step(
                    proc,
                    step_label=f"{step + 1}.{attempt + 1}",
                    resp=resp,
                    parsed_action="parse_error",
                    thought=str(exc),
                )
                if attempt == 0:
                    extra_messages = [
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
            resp_final, _ = _complete_with_context_retry(
                planner_llm,
                sections=sections,
                system_prompt=system_prompt,
                response_model=ReplanDecision,
                base_max_chars=max_prompt_chars,
                extra_messages=[
                    *extra_messages,
                    LLMMessage(
                        role="user",
                        content=(
                            "Replanner spot-check tool budget exhausted. Emit a terminal ReplanDecision "
                            "with action='propose', 'spawn_wave', 'steer', or 'stop' (do NOT use action='tool_call')."
                        ),
                    ),
                ],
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
                _record_proc_llm_step(
                    proc,
                    step_label="final",
                    resp=resp_final,
                    parsed_action=final_parsed.action,
                    thought=final_parsed.summary,
                )
                if final_parsed.action == "propose" and duplicate_candidate_checker is not None:
                    dup_reason = duplicate_candidate_checker(final_parsed.candidate)
                    if dup_reason is not None:
                        return ReplanDecision(action="stop", summary=dup_reason), total_usage
                if final_parsed.action != "tool_call":
                    return final_parsed, total_usage
            except (ValidationError, json.JSONDecodeError, ValueError):
                pass
            return ReplanDecision(action="stop", summary="Replanner tool budget exhausted."), total_usage

        tc = parsed.tool_call
        tname = tc.name if tc is not None else "<missing>"
        targs = dict(tc.args) if tc is not None else {}
        tool_res, from_cache = _run_replan_tool(tname, targs, tool_map)
        _record_proc_tool_result(
            proc,
            step_num=step + 1,
            tool_name=tname,
            tool_args=targs,
            tool_res=tool_res,
            cached=from_cache,
        )

        replan_tool_trace.append(
            {
                "step": step + 1,
                "tool": tc.name if tc is not None else None,
                "args": targs,
                "ok": tool_res.ok,
                "cached": from_cache,
                "output": _clip(json.dumps(tool_res.output, ensure_ascii=False, default=str), dep_out_max)
                if tool_res.output is not None
                else None,
                "error": _clip(tool_res.error, 300) if tool_res.error else None,
                "artifacts": [a.ref_id for a in tool_res.artifacts],
            }
        )

    raise ValueError(f"Replanner failed to emit valid ReplanDecision: {last_err}")
