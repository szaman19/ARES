"""Tiered domain-agnostic ProcStore introspection tools for the L2 Replanner."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal

from pydantic import BaseModel, Field

from ares.ext.llm.base import LLMClient, LLMMessage, LLMResponse
from ares.ext.tools.base import Tool, ToolContext, ToolResult
from ares.store import ProcStore
from ares.types import Usage

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?```", re.DOTALL | re.IGNORECASE)


class _EvidenceItem(BaseModel):
    step: str = ""
    quote: str = ""


class _ProcAskAnswer(BaseModel):
    answer: str
    evidence: list[_EvidenceItem] = Field(default_factory=list)
    not_in_record: bool = False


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


def _strip_proc_path_prefix(raw_path: str) -> str:
    cleaned = raw_path.strip().lstrip("/")
    for prefix in ("proc/tasks/", "tasks/", "proc/"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
            break
    return cleaned.strip("/")


def _keywords_from_question(question: str) -> list[str]:
    tokens = re.findall(r"[A-Za-z0-9_.-]{3,}", question.lower())
    seen: list[str] = []
    for tok in tokens:
        if tok not in seen:
            seen.append(tok)
    return seen[:12]


def _build_task_frame_context(
    proc_store: ProcStore,
    task_id: str,
    question: str,
    *,
    max_chars: int = 12000,
) -> str | None:
    meta = proc_store.read_meta(task_id)
    if meta is None:
        return None
    outcome = proc_store.read_outcome(task_id)
    logs = proc_store.read_log(task_id, offset=0, limit=500)
    files = proc_store.list_files(task_id)

    parts: list[str] = [
        f"TASK_ID: {task_id}",
        f"META: {json.dumps(meta, ensure_ascii=False, default=str)}",
    ]
    if outcome is not None:
        parts.append(f"OUTCOME: {json.dumps(outcome, ensure_ascii=False, default=str)}")
    if files:
        parts.append(f"FILES: {json.dumps(files, ensure_ascii=False)}")

    # Compact chronological log summary + full records prioritized by question keywords / tail
    if logs:
        parts.append("LOG_RECORDS:")
        # Always keep up to first 4 records (prompt/start) and newest tail records
        for entry in logs:
            line = f"[seq={entry.get('seq')} attempt={entry.get('attempt')} kind={entry.get('kind')} file_ref={entry.get('file_ref')}] {json.dumps(entry.get('data', {}), ensure_ascii=False, default=str)}"
            if len(line) > 1200:
                line = line[:1185] + "...[truncated]"
            parts.append(line)

    keywords = _keywords_from_question(question)
    budget_used = sum(len(p) + 1 for p in parts)
    remaining = max(0, max_chars - budget_used)

    if remaining > 200 and files:
        # Rank files by keyword match, putting non-prompt tool outputs / llm texts first, then prompt files
        scored_files: list[tuple[int, str]] = []
        for fmeta in files:
            fname = str(fmeta["name"])
            try:
                content = proc_store.read_file_slice(task_id, fname, offset=0, limit=8000)["text"]
            except OSError:
                continue
            low = content.lower()
            kw_hits = sum(1 for kw in keywords if kw in low)
            is_prompt = fname.startswith("prompt_")
            score = kw_hits * 10 + (0 if is_prompt else 2)
            scored_files.append((score, fname))

        scored_files.sort(key=lambda pair: (-pair[0], pair[1]))
        for _score, fname in scored_files:
            if remaining <= 200:
                break
            chunk_limit = min(4000, remaining - 80)
            slice_res = proc_store.read_file_slice(task_id, fname, offset=0, limit=chunk_limit)
            block = f"FILE {fname}:\n{slice_res['text']}"
            parts.append(block)
            remaining -= len(block) + 1

    joined = "\n".join(parts)
    if len(joined) > max_chars:
        return joined[: max_chars - 16] + "\n...[bounded]"
    return joined


class ProcSearchTool(Tool):
    """Guided keyword search across all task execution frames in ProcStore."""

    name: str = "proc_search"
    description: str = (
        "Search raw prompts, reasoning traces, tool results, and outcomes across prior and active tasks."
    )
    parameters_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Case-insensitive keyword or identifier to search for."},
            "task_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional list of task_ids to restrict the search.",
            },
            "state": {"type": "string", "description": "Optional L1 state filter (e.g. 'execute_task')."},
            "max_hits": {"type": "integer", "description": "Max snippets to return (default 12, max 30)."},
        },
        "required": ["query"],
    }

    def __init__(self, proc_store: ProcStore) -> None:
        self._proc_store = proc_store

    def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        _ = ctx
        query = str(args.get("query") or "").strip()
        if not query:
            return ToolResult(ok=False, error="query must be a non-empty string")
        raw_tids = args.get("task_ids")
        task_ids = [str(t) for t in raw_tids] if isinstance(raw_tids, list) else None
        state = str(args["state"]) if args.get("state") else None
        max_hits = max(1, min(30, int(args.get("max_hits") or 12)))
        hits = self._proc_store.search_text(
            query,
            task_ids=task_ids,
            state=state,
            max_hits=max_hits,
        )
        return ToolResult(
            ok=True,
            output={"query": query, "total_returned": len(hits), "hits": hits},
        )


class ProcReadTool(Tool):
    """Guided structured inspection of one task frame (summary, log, or spilled file slice)."""

    name: str = "proc_read"
    description: str = (
        "Inspect a task's raw execution record: section='summary', 'log', or 'file' (with file_name)."
    )
    parameters_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "task_id": {"type": "string"},
            "section": {"type": "string", "enum": ["summary", "log", "file"], "default": "summary"},
            "file_name": {"type": "string", "description": "Required when section='file'."},
            "attempt": {"type": "integer", "description": "Optional attempt number filter."},
            "offset": {"type": "integer", "default": 0},
            "limit": {"type": "integer", "default": 3000},
        },
        "required": ["task_id"],
    }

    def __init__(self, proc_store: ProcStore) -> None:
        self._proc_store = proc_store

    def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        _ = ctx
        task_id = str(args.get("task_id") or "").strip()
        if not task_id:
            return ToolResult(ok=False, error="task_id is required")
        meta = self._proc_store.read_meta(task_id)
        if meta is None:
            return ToolResult(ok=False, error=f"Unknown task_id: {task_id!r}")

        section = str(args.get("section") or "summary").strip()
        attempt = int(args["attempt"]) if args.get("attempt") is not None else None
        offset = max(0, int(args.get("offset") or 0))
        limit = max(1, min(12000, int(args.get("limit") or 3000)))

        if section == "summary":
            outcome = self._proc_store.read_outcome(task_id)
            files = self._proc_store.list_files(task_id)
            logs = self._proc_store.read_log(task_id, attempt=attempt, offset=0, limit=50)
            log_index = [
                {
                    "seq": e.get("seq"),
                    "attempt": e.get("attempt"),
                    "kind": e.get("kind"),
                    "file_ref": e.get("file_ref"),
                    "data_keys": sorted((e.get("data") or {}).keys()),
                }
                for e in logs
            ]
            return ToolResult(
                ok=True,
                output={
                    "task_id": task_id,
                    "meta": meta,
                    "outcome": outcome,
                    "files": files,
                    "log_index": log_index,
                },
            )

        if section == "log":
            entries = self._proc_store.read_log(
                task_id,
                attempt=attempt,
                offset=offset,
                limit=max(1, min(100, limit)),
            )
            # Enforce aggregate character cap
            packed: list[dict[str, Any]] = []
            used = 0
            for entry in entries:
                s = json.dumps(entry, ensure_ascii=False, default=str)
                if used + len(s) > limit and packed:
                    break
                packed.append(entry)
                used += len(s)
            return ToolResult(
                ok=True,
                output={"task_id": task_id, "offset": offset, "count": len(packed), "entries": packed},
            )

        if section == "file":
            fname = str(args.get("file_name") or "").strip()
            if not fname:
                return ToolResult(ok=False, error="file_name is required when section='file'")
            try:
                slice_res = self._proc_store.read_file_slice(
                    task_id,
                    fname,
                    offset=offset,
                    limit=limit,
                )
            except FileNotFoundError as exc:
                avail = [f["name"] for f in self._proc_store.list_files(task_id)]
                return ToolResult(
                    ok=False,
                    error=f"{exc}. Available files for {task_id!r}: {avail}",
                )
            except ValueError as exc:
                return ToolResult(ok=False, error=str(exc))
            return ToolResult(ok=True, output={"task_id": task_id, **slice_res})

        return ToolResult(ok=False, error=f"Unsupported section {section!r}; expected 'summary', 'log', or 'file'")


class ProcAskTool(Tool):
    """Parallel communication-agent introspection over specific task execution records."""

    name: str = "proc_ask"
    description: str = (
        "Ask targeted natural-language questions to specific tasks' raw execution records in parallel. "
        "Args: queries=[{\"task_id\": \"...\", \"question\": \"...\"}] (or single task_id + question)."
    )
    parameters_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "queries": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "task_id": {"type": "string"},
                        "question": {"type": "string"},
                    },
                    "required": ["task_id", "question"],
                },
                "description": "Batch of (task_id, question) pairs to answer in parallel.",
            },
            "task_id": {"type": "string", "description": "Single task_id shorthand if queries list is omitted."},
            "question": {"type": "string", "description": "Single question shorthand if queries list is omitted."},
        },
    }

    def __init__(
        self,
        proc_store: ProcStore,
        *,
        worker_llm: LLMClient,
        record_worker_usage: Callable[[Usage], None] | None = None,
        max_queries: int = 4,
    ) -> None:
        self._proc_store = proc_store
        self._worker_llm = worker_llm
        self._record_worker_usage = record_worker_usage
        self._max_queries = max(1, max_queries)

    def _answer_one(self, task_id: str, question: str) -> dict[str, Any]:
        frame_text = _build_task_frame_context(self._proc_store, task_id, question, max_chars=12000)
        if frame_text is None:
            return {
                "task_id": task_id,
                "question": question,
                "answer": "",
                "evidence": [],
                "not_in_record": True,
                "error": f"Unknown task_id: {task_id!r}",
            }

        sys_prompt = (
            "You are a Task Communication Agent answering strictly from ONE task's raw execution frame "
            "(initial prompt, reasoning, tool calls/results, verification, and outcome). "
            "Do NOT extrapolate or invent facts. If the requested fact is not present in the record, "
            "set not_in_record=true and state clearly what is missing. "
            "Return JSON matching: {\"answer\": \"...\", \"evidence\": [{\"step\": \"...\", \"quote\": \"...\"}], \"not_in_record\": false}."
        )
        user_msg = f"Question:\n{question}\n\nTask Execution Record:\n{frame_text}"
        try:
            resp = self._worker_llm.complete(
                [LLMMessage(role="user", content=user_msg)],
                system=sys_prompt,
                response_model=_ProcAskAnswer,
                temperature=0.0,
            )
            usage = _usage_from_llm(resp)
            if self._record_worker_usage is not None:
                self._record_worker_usage(usage)

            if isinstance(resp.parsed, _ProcAskAnswer):
                ans = resp.parsed
            elif isinstance(resp.parsed, BaseModel):
                ans = _ProcAskAnswer.model_validate(resp.parsed.model_dump())
            else:
                cleaned = _strip_markup_and_think(resp.text or "")
                try:
                    ans = _ProcAskAnswer.model_validate_json(cleaned)
                except Exception:  # noqa: BLE001
                    ans = _ProcAskAnswer(
                        answer=cleaned or "No answer text returned.",
                        evidence=[],
                        not_in_record=False,
                    )
            return {
                "task_id": task_id,
                "question": question,
                "answer": ans.answer,
                "evidence": [e.model_dump() for e in ans.evidence[:5]],
                "not_in_record": ans.not_in_record,
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "task_id": task_id,
                "question": question,
                "answer": "",
                "evidence": [],
                "not_in_record": True,
                "error": f"{type(exc).__name__}: {exc}",
            }

    def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        _ = ctx
        raw_queries = args.get("queries")
        norm_queries: list[tuple[str, str]] = []
        if isinstance(raw_queries, list):
            for item in raw_queries:
                if isinstance(item, dict):
                    tid = str(item.get("task_id") or "").strip()
                    q = str(item.get("question") or "").strip()
                    if tid and q:
                        norm_queries.append((tid, q))
        if not norm_queries and args.get("task_id") and args.get("question"):
            norm_queries.append((str(args["task_id"]).strip(), str(args["question"]).strip()))

        if not norm_queries:
            return ToolResult(ok=False, error="Provide non-empty queries=[{'task_id': ..., 'question': ...}].")

        capped = norm_queries[: self._max_queries]
        if len(capped) == 1:
            answers = [self._answer_one(capped[0][0], capped[0][1])]
        else:
            with ThreadPoolExecutor(max_workers=min(4, len(capped))) as pool:
                futures = [pool.submit(self._answer_one, tid, q) for tid, q in capped]
                answers = [f.result() for f in futures]

        return ToolResult(
            ok=True,
            output={
                "answers": answers,
                "truncated_queries": max(0, len(norm_queries) - len(capped)),
            },
        )


class ProcLsTool(Tool):
    """Pure-Python virtual ProcFS directory listing rooted at ProcStore."""

    name: str = "proc_ls"
    description: str = (
        "List tasks in /proc or entries inside /proc/<task_id> or /proc/<task_id>/files."
    )
    parameters_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "default": "", "description": "'' | '<task_id>' | '<task_id>/files'"},
            "limit": {"type": "integer", "default": 40},
        },
    }

    def __init__(self, proc_store: ProcStore) -> None:
        self._proc_store = proc_store

    def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        _ = ctx
        rel = _strip_proc_path_prefix(str(args.get("path") or ""))
        if ".." in rel.split("/"):
            return ToolResult(ok=False, error="Path traversal ('..') is not allowed.")
        limit = max(1, min(100, int(args.get("limit") or 40)))

        if not rel:
            tasks = self._proc_store.list_tasks(limit=limit, newest_first=True)
            entries = [
                {
                    "task_id": t["task_id"],
                    "state": t["state"],
                    "status": t["status"],
                    "attempt": t["attempt"],
                }
                for t in tasks
            ]
            return ToolResult(ok=True, output={"path": "/", "entries": entries})

        parts = [p for p in rel.split("/") if p]
        task_id = parts[0]
        meta = self._proc_store.read_meta(task_id)
        if meta is None:
            return ToolResult(ok=False, error=f"Unknown task_id: {task_id!r}")

        if len(parts) == 1:
            items = ["meta.json"]
            if self._proc_store.read_outcome(task_id) is not None:
                items.append("outcome.json")
            if self._proc_store.read_log(task_id, limit=1):
                items.append("log.jsonl")
            if self._proc_store.list_files(task_id):
                items.append("files/")
            return ToolResult(ok=True, output={"path": task_id, "entries": items})

        if len(parts) == 2 and parts[1] == "files":
            return ToolResult(
                ok=True,
                output={"path": f"{task_id}/files", "entries": self._proc_store.list_files(task_id)},
            )

        return ToolResult(ok=False, error=f"Unsupported proc_ls path: {rel!r}")


class ProcGrepTool(Tool):
    """Pure-Python regex/literal grep across ProcStore execution records."""

    name: str = "proc_grep"
    description: str = "Search task frames in /proc using a case-insensitive regex or substring pattern."
    parameters_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "pattern": {"type": "string"},
            "task_id": {"type": "string", "description": "Optional single task_id filter."},
            "max_hits": {"type": "integer", "default": 20},
        },
        "required": ["pattern"],
    }

    def __init__(self, proc_store: ProcStore) -> None:
        self._proc_store = proc_store

    def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        _ = ctx
        pattern = str(args.get("pattern") or "")
        if not pattern.strip():
            return ToolResult(ok=False, error="pattern must be non-empty")
        max_hits = max(1, min(50, int(args.get("max_hits") or 20)))
        tid_filter = [str(args["task_id"]).strip()] if args.get("task_id") else None

        try:
            regex: re.Pattern[str] | None = re.compile(pattern, re.IGNORECASE)
        except re.error:
            regex = re.compile(re.escape(pattern), re.IGNORECASE)

        tasks = (
            [{"task_id": t} for t in tid_filter]
            if tid_filter is not None
            else self._proc_store.list_tasks(newest_first=True)
        )
        hits: list[dict[str, Any]] = []

        def _scan_lines(tid: str, source: str, text: str) -> bool:
            for idx, line in enumerate(text.splitlines(), start=1):
                if len(hits) >= max_hits:
                    return True
                m = regex.search(line)
                if m is not None:
                    start = max(0, m.start() - 100)
                    end = min(len(line), m.end() + 140)
                    hits.append(
                        {
                            "task_id": tid,
                            "source": source,
                            "line": idx,
                            "snippet": line[start:end],
                        }
                    )
            return False

        for item in tasks:
            tid = str(item["task_id"])
            meta = self._proc_store.read_meta(tid)
            if meta is None:
                continue
            if _scan_lines(tid, "meta.json", json.dumps(meta, indent=2, ensure_ascii=False, default=str)):
                break
            outcome = self._proc_store.read_outcome(tid)
            if outcome is not None:
                if _scan_lines(tid, "outcome.json", json.dumps(outcome, indent=2, ensure_ascii=False, default=str)):
                    break
            logs = self._proc_store.read_log(tid, offset=0, limit=1000)
            if logs:
                log_text = "\n".join(json.dumps(e, ensure_ascii=False, default=str) for e in logs)
                if _scan_lines(tid, "log.jsonl", log_text):
                    break
            for fmeta in self._proc_store.list_files(tid):
                fname = str(fmeta["name"])
                try:
                    raw = self._proc_store.read_file_slice(tid, fname, offset=0, limit=256_000)["text"]
                except OSError:
                    continue
                if _scan_lines(tid, f"files/{fname}", raw):
                    return ToolResult(ok=True, output={"pattern": pattern, "hits": hits})

        return ToolResult(ok=True, output={"pattern": pattern, "hits": hits})


class ProcReadLinesTool(Tool):
    """Pure-Python 1-indexed line reader for virtual /proc files."""

    name: str = "proc_read_lines"
    description: str = (
        "Read 1-indexed lines from '<task_id>/meta.json', '<task_id>/outcome.json', "
        "'<task_id>/log.jsonl', or '<task_id>/files/<name>'."
    )
    parameters_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "start_line": {"type": "integer", "default": 1},
            "end_line": {"type": "integer", "default": 80},
        },
        "required": ["path"],
    }

    def __init__(self, proc_store: ProcStore) -> None:
        self._proc_store = proc_store

    def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        _ = ctx
        rel = _strip_proc_path_prefix(str(args.get("path") or ""))
        if not rel or ".." in rel.split("/"):
            return ToolResult(ok=False, error=f"Invalid proc path: {args.get('path')!r}")
        parts = [p for p in rel.split("/") if p]
        if len(parts) < 2:
            return ToolResult(ok=False, error="Expected '<task_id>/<file>' path.")

        task_id = parts[0]
        start_line = max(1, int(args.get("start_line") or 1))
        end_line = max(start_line, int(args.get("end_line") or (start_line + 79)))

        text: str | None = None
        if parts[1] == "meta.json" and len(parts) == 2:
            meta = self._proc_store.read_meta(task_id)
            if meta is not None:
                text = json.dumps(meta, indent=2, ensure_ascii=False, default=str)
        elif parts[1] == "outcome.json" and len(parts) == 2:
            out = self._proc_store.read_outcome(task_id)
            if out is not None:
                text = json.dumps(out, indent=2, ensure_ascii=False, default=str)
        elif parts[1] == "log.jsonl" and len(parts) == 2:
            logs = self._proc_store.read_log(task_id, offset=0, limit=2000)
            if logs or self._proc_store.read_meta(task_id) is not None:
                text = "\n".join(json.dumps(e, ensure_ascii=False, default=str) for e in logs)
        elif parts[1] == "files" and len(parts) == 3:
            try:
                text = self._proc_store.read_file_slice(task_id, parts[2], offset=0, limit=500_000)["text"]
            except FileNotFoundError as exc:
                avail = [f["name"] for f in self._proc_store.list_files(task_id)]
                return ToolResult(
                    ok=False,
                    error=f"{exc}. Available files for {task_id!r}: {avail}",
                )
            except ValueError as exc:
                return ToolResult(ok=False, error=str(exc))
        elif len(parts) == 2:
            try:
                text = self._proc_store.read_file_slice(task_id, parts[1], offset=0, limit=500_000)["text"]
            except FileNotFoundError as exc:
                avail = [f["name"] for f in self._proc_store.list_files(task_id)]
                return ToolResult(
                    ok=False,
                    error=f"{exc}. Available files for {task_id!r}: {avail}",
                )
            except ValueError as exc:
                return ToolResult(ok=False, error=str(exc))

        if text is None:
            return ToolResult(ok=False, error=f"Proc file not found: {rel!r}")

        lines = text.splitlines()
        selected = lines[start_line - 1 : end_line]
        numbered = "\n".join(f"{idx}: {line}" for idx, line in enumerate(selected, start=start_line))
        truncated = False
        if len(numbered) > 6000:
            numbered = numbered[:5985] + "\n...[bounded]"
            truncated = True
        return ToolResult(
            ok=True,
            output={
                "path": rel,
                "start_line": start_line,
                "end_line": min(end_line, len(lines)),
                "total_lines": len(lines),
                "truncated": truncated,
                "content": numbered,
            },
        )


def build_proc_tools(
    proc_store: ProcStore,
    *,
    mode: Literal["guided", "fs", "off"],
    worker_llm: LLMClient,
    record_worker_usage: Callable[[Usage], None] | None = None,
    max_queries: int = 4,
    existing_tool_names: Sequence[str] = (),
) -> list[Tool]:
    """Instantiate Replanner introspection tools matched to ``mode``."""
    if mode == "off":
        return []

    taken = set(existing_tool_names)
    candidates: list[Tool]
    ask_tool = ProcAskTool(
        proc_store,
        worker_llm=worker_llm,
        record_worker_usage=record_worker_usage,
        max_queries=max_queries,
    )
    if mode == "fs":
        candidates = [
            ProcLsTool(proc_store),
            ProcGrepTool(proc_store),
            ProcReadLinesTool(proc_store),
            ask_tool,
        ]
    else:
        candidates = [
            ProcSearchTool(proc_store),
            ProcReadTool(proc_store),
            ask_tool,
        ]
    return [t for t in candidates if t.name not in taken]
