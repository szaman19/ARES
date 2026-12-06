"""Opt-in, O(1)-bounded built-in tools for ARES L2 Solver workers."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

from ares.ext.memory.base import NoteIndex
from ares.ext.tools.base import ToolContext, ToolResult
from ares.store import ArtifactStore
from ares.types import ArtifactRef


def _spill_tool_output(
    output: Any,
    store: ArtifactStore,
    max_inline_bytes: int,
    *,
    name: str | None = None,
) -> tuple[Any, list[ArtifactRef]]:
    """Spill oversized tool output to ArtifactStore so inline payloads stay bounded."""
    if output is None:
        return None, []
    if isinstance(output, str):
        raw = output.encode("utf-8", errors="replace")
        if len(raw) <= max_inline_bytes:
            return output, []
        ref = store.put_text(output, name=name)
        return ArtifactStore.make_handle(ref), [ref]

    serialized = json.dumps(output, ensure_ascii=False, sort_keys=True, default=str)
    if len(serialized.encode("utf-8")) <= max_inline_bytes:
        return output, []
    ref = store.put_text(serialized, mime_type="application/json", name=name)
    return ArtifactStore.make_handle(ref), [ref]


def _truncate_str(text: str, max_bytes: int) -> tuple[str, bool]:
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return text, False
    suffix = "\n...[truncated]"
    keep = max(0, max_bytes - len(suffix.encode("utf-8")))
    return encoded[:keep].decode("utf-8", errors="ignore") + suffix, True


def _resolve_allowed_path(
    raw_path: str | Path,
    allowed_roots: Sequence[Path],
    *,
    allow_dot_alias: bool = False,
) -> Path:
    """Resolve ``raw_path`` safely against ``allowed_roots`` (blocking traversal/symlinks)."""
    if not allowed_roots:
        raise PermissionError("No allowed_roots configured for filesystem tool.")

    resolved_roots = [Path(r).resolve(strict=False) for r in allowed_roots]
    path_str = str(raw_path).strip()
    if not path_str:
        raise ValueError("Path must be non-empty.")

    p = Path(path_str)
    if allow_dot_alias and path_str == ".":
        cwd_res = Path.cwd().resolve(strict=False)
        for root in resolved_roots:
            if cwd_res == root or cwd_res.is_relative_to(root):
                return cwd_res
        return resolved_roots[0]

    candidates: list[Path] = []
    if p.is_absolute():
        candidates.append(p.resolve(strict=False))
    else:
        cwd_candidate = (Path.cwd() / p).resolve(strict=False)
        candidates.append(cwd_candidate)
        for root in resolved_roots:
            candidates.append((root / p).resolve(strict=False))

    in_bounds = [
        cand
        for cand in candidates
        if any(cand == root or cand.is_relative_to(root) for root in resolved_roots)
    ]
    if not in_bounds:
        raise PermissionError(f"Path {path_str!r} escapes allowed_roots.")
    for cand in in_bounds:
        if cand.exists():
            return cand
    return in_bounds[0]


class FunctionTool:
    """Adapter wrapping a Python callable as an ARES L2 ``Tool``."""

    def __init__(
        self,
        *,
        name: str,
        description: str,
        parameters_schema: dict[str, Any],
        fn: Callable[[dict[str, Any], ToolContext], ToolResult | Any],
    ) -> None:
        self.name = name
        self.description = description
        self.parameters_schema = parameters_schema
        self._fn = fn

    def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            res = self._fn(args, ctx)
            if isinstance(res, ToolResult):
                return res
            return ToolResult(ok=True, output=res)
        except Exception as exc:  # noqa: BLE001
            return ToolResult(ok=False, error=f"{type(exc).__name__}: {exc}")


class ReadArtifactTool:
    """Read bounded slices or list metadata from ``ArtifactStore``."""

    name = "read_artifact"
    description = (
        "Read a bounded character slice from an ArtifactStore ref_id, or list stored artifacts."
    )
    parameters_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "ref_id": {"type": "string", "description": "Artifact ref_id (e.g. art_...)"},
            "offset": {"type": "integer", "minimum": 0, "default": 0},
            "limit": {"type": "integer", "minimum": 1, "default": 2048},
            "list_refs": {"type": "boolean", "default": False},
        },
    }

    def __init__(self, *, max_inline_bytes: int = 4096) -> None:
        self.max_inline_bytes = max_inline_bytes

    def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        if args.get("list_refs"):
            refs = [
                {
                    "ref_id": r.ref_id,
                    "byte_size": r.byte_size,
                    "mime_type": r.mime_type,
                    "preview": r.preview,
                }
                for r in ctx.store.list_refs()[:50]
            ]
            return ToolResult(ok=True, output={"artifacts": refs})

        ref_id = args.get("ref_id")
        if not isinstance(ref_id, str) or not ref_id.strip():
            return ToolResult(ok=False, error="ref_id is required unless list_refs=true")

        offset = max(0, int(args.get("offset", 0)))
        limit = max(1, min(int(args.get("limit", 2048)), self.max_inline_bytes))
        ref = ctx.store.get_ref(ref_id)
        if ref is None:
            return ToolResult(ok=False, error=f"Unknown artifact ref: {ref_id}")
        try:
            full_text = ctx.store.get_text(ref_id)
        except UnicodeDecodeError:
            return ToolResult(
                ok=False,
                error=f"Artifact {ref_id} is binary ({ref.byte_size} bytes, {ref.mime_type}).",
            )
        except Exception as exc:  # noqa: BLE001
            return ToolResult(ok=False, error=f"Failed reading artifact {ref_id}: {exc}")

        chunk = full_text[offset : offset + limit]
        return ToolResult(
            ok=True,
            output={
                "ref_id": ref_id,
                "offset": offset,
                "limit": limit,
                "total_chars": len(full_text),
                "has_more": (offset + len(chunk)) < len(full_text),
                "content": chunk,
            },
        )


class ReadFileTool:
    """Read bounded line ranges or character slices from files within ``allowed_roots``."""

    name = "read_file"
    description = (
        "Read a bounded line range or character slice from a file inside allowed data sources."
    )
    parameters_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path to read"},
            "start_line": {"type": "integer", "minimum": 1, "default": 1},
            "max_lines": {"type": "integer", "minimum": 1, "default": 100},
            "offset": {"type": "integer", "minimum": 0},
            "limit": {"type": "integer", "minimum": 1},
        },
        "required": ["path"],
    }

    def __init__(
        self,
        allowed_roots: Sequence[str | Path],
        *,
        max_inline_bytes: int = 4096,
    ) -> None:
        self.allowed_roots = [Path(r) for r in allowed_roots]
        self.max_inline_bytes = max_inline_bytes

    def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        raw_path = args.get("path", "")
        try:
            resolved = _resolve_allowed_path(str(raw_path), self.allowed_roots)
        except (PermissionError, ValueError) as exc:
            return ToolResult(ok=False, error=str(exc))

        if not resolved.exists():
            return ToolResult(ok=False, error=f"File not found: {raw_path}")
        if not resolved.is_file():
            return ToolResult(ok=False, error=f"Not a file: {raw_path}")

        raw_bytes = resolved.read_bytes()
        if b"\x00" in raw_bytes[:8192]:
            return ToolResult(ok=False, error=f"Binary file cannot be read as text: {raw_path}")
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            return ToolResult(ok=False, error=f"Non-UTF-8 file cannot be decoded: {raw_path}")

        if args.get("offset") is not None or args.get("limit") is not None:
            offset = max(0, int(args.get("offset") or 0))
            limit = max(1, int(args.get("limit") or self.max_inline_bytes))
            sliced = text[offset : offset + limit]
            payload: dict[str, Any] = {
                "path": str(resolved),
                "offset": offset,
                "total_chars": len(text),
                "has_more": (offset + len(sliced)) < len(text),
                "content": sliced,
            }
        else:
            start_line = max(1, int(args.get("start_line") or 1))
            max_lines = max(1, int(args.get("max_lines") or 100))
            lines = text.splitlines()
            start_idx = start_line - 1
            end_idx = start_idx + max_lines
            chunk = "\n".join(lines[start_idx:end_idx])
            payload = {
                "path": str(resolved),
                "start_line": start_line,
                "end_line": min(end_idx, len(lines)),
                "total_lines": len(lines),
                "has_more": end_idx < len(lines),
                "content": chunk,
            }

        bounded, artifacts = _spill_tool_output(
            payload,
            ctx.store,
            self.max_inline_bytes,
            name=resolved.name,
        )
        return ToolResult(ok=True, output=bounded, artifacts=artifacts)


class ListDirTool:
    """List directory entries safely within ``allowed_roots``."""

    name = "list_dir"
    description = "List bounded directory entries inside allowed data sources."
    parameters_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "default": "."},
            "glob": {"type": "string"},
            "recursive": {"type": "boolean", "default": False},
            "max_entries": {"type": "integer", "minimum": 1, "default": 100},
        },
    }

    def __init__(
        self,
        allowed_roots: Sequence[str | Path],
        *,
        max_entries: int = 100,
    ) -> None:
        self.allowed_roots = [Path(r) for r in allowed_roots]
        self.max_entries = max_entries

    def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        _ = ctx
        raw_path = args.get("path", ".")
        try:
            resolved = _resolve_allowed_path(
                str(raw_path),
                self.allowed_roots,
                allow_dot_alias=True,
            )
        except (PermissionError, ValueError) as exc:
            return ToolResult(ok=False, error=str(exc))

        if not resolved.exists():
            return ToolResult(ok=False, error=f"Directory not found: {raw_path}")
        if not resolved.is_dir():
            return ToolResult(ok=False, error=f"Not a directory: {raw_path}")

        glob_pat = args.get("glob")
        recursive = bool(args.get("recursive", False))
        cap = max(1, min(int(args.get("max_entries") or self.max_entries), self.max_entries))
        entries: list[dict[str, Any]] = []
        total_seen = 0

        if recursive:
            resolved_roots = [Path(r).resolve(strict=False) for r in self.allowed_roots]
            for root_dir, dirnames, filenames in os.walk(resolved):
                dirnames.sort()
                filenames.sort()
                root_p = Path(root_dir)
                for item_name in [*dirnames, *filenames]:
                    child = root_p / item_name
                    res_c = child.resolve(strict=False)
                    if not any(res_c == r or res_c.is_relative_to(r) for r in resolved_roots):
                        continue
                    rel_name = str(child.relative_to(resolved))
                    if glob_pat and not (fnmatch(child.name, str(glob_pat)) or fnmatch(rel_name, str(glob_pat))):
                        continue
                    total_seen += 1
                    if len(entries) < cap:
                        is_dir = child.is_dir()
                        entries.append(
                            {
                                "name": rel_name,
                                "kind": "dir" if is_dir else "file",
                                "size": None if is_dir else child.stat().st_size,
                            }
                        )
        else:
            children = sorted(resolved.iterdir(), key=lambda p: p.name)
            for child in children:
                if glob_pat and not fnmatch(child.name, str(glob_pat)):
                    continue
                total_seen += 1
                if len(entries) >= cap:
                    continue
                is_dir = child.is_dir()
                entry: dict[str, Any] = {
                    "name": child.name,
                    "kind": "dir" if is_dir else "file",
                    "size": None if is_dir else child.stat().st_size,
                }
                if is_dir:
                    try:
                        entry["child_count"] = sum(1 for _ in child.iterdir())
                    except OSError:
                        pass
                entries.append(entry)

        return ToolResult(
            ok=True,
            output={
                "path": str(resolved),
                "entries": entries,
                "truncated": total_seen > len(entries),
            },
        )


class SearchTextTool:
    """Bounded substring or regex search across files in ``allowed_roots``."""

    name = "search_text"
    description = "Search for text or regex matches across allowed files/directories."
    parameters_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "Substring or regex to search for"},
            "path": {"type": "string", "description": "Optional file or directory path"},
            "regex": {"type": "boolean", "default": False},
            "max_matches": {"type": "integer", "minimum": 1, "default": 50},
        },
        "required": ["pattern"],
    }

    def __init__(
        self,
        allowed_roots: Sequence[str | Path],
        *,
        max_matches: int = 50,
        max_inline_bytes: int = 4096,
    ) -> None:
        self.allowed_roots = [Path(r) for r in allowed_roots]
        self.max_matches = max_matches
        self.max_inline_bytes = max_inline_bytes

    def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        pattern = args.get("pattern")
        if not isinstance(pattern, str) or not pattern:
            return ToolResult(ok=False, error="pattern must be a non-empty string")

        use_regex = bool(args.get("regex", False))
        compiled: re.Pattern[str] | None = None
        if use_regex:
            try:
                compiled = re.compile(pattern)
            except re.error as exc:
                return ToolResult(ok=False, error=f"Invalid regex pattern: {exc}")

        raw_path = args.get("path")
        targets: list[Path] = []
        if raw_path is not None and str(raw_path).strip():
            try:
                resolved = _resolve_allowed_path(
                    str(raw_path),
                    self.allowed_roots,
                    allow_dot_alias=True,
                )
            except (PermissionError, ValueError) as exc:
                return ToolResult(ok=False, error=str(exc))
            if not resolved.exists():
                return ToolResult(ok=False, error=f"Path not found: {raw_path}")
            targets = [resolved]
        else:
            if not self.allowed_roots:
                return ToolResult(ok=False, error="No allowed_roots configured.")
            targets = [Path(r).resolve(strict=False) for r in self.allowed_roots if Path(r).exists()]

        resolved_roots = [Path(r).resolve(strict=False) for r in self.allowed_roots]
        cap = max(1, min(int(args.get("max_matches") or self.max_matches), self.max_matches))
        matches: list[dict[str, Any]] = []

        def _scan_file(file_path: Path) -> None:
            if len(matches) >= cap:
                return
            res_f = file_path.resolve(strict=False)
            if not any(res_f == r or res_f.is_relative_to(r) for r in resolved_roots):
                return
            try:
                raw_bytes = res_f.read_bytes()
            except OSError:
                return
            if b"\x00" in raw_bytes[:8192]:
                return
            try:
                text = raw_bytes.decode("utf-8")
            except UnicodeDecodeError:
                return
            for line_no, line in enumerate(text.splitlines(), start=1):
                hit = bool(compiled.search(line)) if compiled is not None else (pattern in line)
                if hit:
                    snippet = line[:240] + ("..." if len(line) > 240 else "")
                    matches.append({"path": str(res_f), "line": line_no, "text": snippet})
                    if len(matches) >= cap:
                        return

        for target in targets:
            if len(matches) >= cap:
                break
            if target.is_file():
                _scan_file(target)
            elif target.is_dir():
                for root_dir, dirnames, filenames in os.walk(target):
                    dirnames.sort()
                    for fname in sorted(filenames):
                        _scan_file(Path(root_dir) / fname)
                        if len(matches) >= cap:
                            break
                    if len(matches) >= cap:
                        break

        payload = {"pattern": pattern, "matches": matches, "count": len(matches)}
        bounded, artifacts = _spill_tool_output(
            payload,
            ctx.store,
            self.max_inline_bytes,
            name="search_matches.json",
        )
        return ToolResult(ok=True, output=bounded, artifacts=artifacts)


class PythonExecTool:
    """Isolated subprocess Python code execution tool with hard timeout and bounded output."""

    name = "run_python"
    description = (
        "Execute a short Python snippet in an isolated subprocess and return bounded stdout/stderr."
    )
    parameters_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "code": {"type": "string", "description": "Python source code to execute"},
        },
        "required": ["code"],
    }

    def __init__(
        self,
        *,
        timeout_s: float = 10.0,
        cwd: str | Path | None = None,
        allowed_read_roots: Sequence[str | Path] = (),
        max_inline_bytes: int = 4096,
    ) -> None:
        self.timeout_s = float(timeout_s)
        self.cwd = Path(cwd) if cwd is not None else None
        self.allowed_read_roots = [Path(r).resolve(strict=False) for r in allowed_read_roots]
        self.max_inline_bytes = max_inline_bytes

    def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        code = args.get("code")
        if not isinstance(code, str) or not code.strip():
            return ToolResult(ok=False, error="code must be a non-empty string")

        clean_env: dict[str, str] = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONIOENCODING": "utf-8",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        if self.allowed_read_roots:
            clean_env["ARES_DATA_ROOTS"] = os.pathsep.join(str(r) for r in self.allowed_read_roots)

        tmp_ctx = tempfile.TemporaryDirectory(prefix="ares_pytool_") if self.cwd is None else None
        work_dir = Path(tmp_ctx.name) if tmp_ctx is not None else self.cwd
        try:
            proc = subprocess.run(
                [sys.executable, "-c", code],
                cwd=str(work_dir) if work_dir is not None else None,
                env=clean_env,
                text=True,
                capture_output=True,
                timeout=self.timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raw_out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            raw_err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            artifacts: list[ArtifactRef] = []
            combined = f"stdout:\n{raw_out}\nstderr:\n{raw_err}".strip()
            if len(combined.encode("utf-8")) > self.max_inline_bytes:
                artifacts.append(ctx.store.put_text(combined, name="python_timeout.log"))
            b_out, _ = _truncate_str(raw_out, self.max_inline_bytes // 2)
            b_err, _ = _truncate_str(raw_err, self.max_inline_bytes // 2)
            return ToolResult(
                ok=False,
                output={"returncode": None, "stdout": b_out, "stderr": b_err},
                error=f"Python execution timed out after {self.timeout_s}s",
                artifacts=artifacts,
            )
        finally:
            if tmp_ctx is not None:
                tmp_ctx.cleanup()

        raw_stdout = proc.stdout or ""
        raw_stderr = proc.stderr or ""
        artifacts = []
        full_log = f"stdout:\n{raw_stdout}\nstderr:\n{raw_stderr}".strip()
        if (
            len(raw_stdout.encode("utf-8")) + len(raw_stderr.encode("utf-8"))
            > self.max_inline_bytes
        ):
            artifacts.append(ctx.store.put_text(full_log, name="python_output.log"))

        half = max(256, self.max_inline_bytes // 2)
        b_out, _ = _truncate_str(raw_stdout, half)
        b_err, _ = _truncate_str(raw_stderr, half)
        ok = proc.returncode == 0
        error_msg = None if ok else (b_err or f"Python exited with code {proc.returncode}")
        return ToolResult(
            ok=ok,
            output={"returncode": proc.returncode, "stdout": b_out, "stderr": b_err},
            error=error_msg,
            artifacts=artifacts,
        )


class SearchNotesTool:
    """Query the shared L2 ``NoteIndex`` for bounded cross-branch notes."""

    name = "search_notes"
    description = "Search shared cross-branch discovery notes in NoteIndex."
    parameters_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query keywords"},
            "tags": {"type": "array", "items": {"type": "string"}},
            "limit": {"type": "integer", "minimum": 1, "maximum": 20, "default": 5},
        },
        "required": ["query"],
    }

    def __init__(self, note_index: NoteIndex, *, default_limit: int = 5) -> None:
        self.note_index = note_index
        self.default_limit = default_limit

    def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        _ = ctx
        query = str(args.get("query", ""))
        raw_tags = args.get("tags")
        tags = [str(t) for t in raw_tags] if isinstance(raw_tags, list) else None
        limit = max(1, min(int(args.get("limit") or self.default_limit), 20))
        hits = self.note_index.search(query, tags=tags, limit=limit)
        return ToolResult(
            ok=True,
            output=[
                {
                    "note_id": h.note.note_id,
                    "title": h.note.title,
                    "summary": h.note.summary,
                    "tags": h.note.tags,
                    "artifact_refs": h.note.artifact_refs,
                    "parent_note_id": h.note.parent_note_id,
                    "score": h.score,
                }
                for h in hits
            ],
        )
