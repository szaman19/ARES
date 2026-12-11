"""Content-addressed artifact storage and atomic checkpoint persistence."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ares.types import ArtifactRef, Event

_HANDLE_KEY = "__ares_ref__"
_PREVIEW_CHARS = 120


def _make_preview(data: bytes) -> str:
    text = data[: _PREVIEW_CHARS * 4].decode("utf-8", errors="replace")
    collapsed = " ".join(text.split())
    if len(collapsed) > _PREVIEW_CHARS:
        return collapsed[: _PREVIEW_CHARS - 3] + "..."
    return collapsed


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=target.parent,
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


class ArtifactStore:
    """Thread-safe content-addressed store for large or binary task outputs.

    Supports both in-memory operation (``root_dir=None``) and disk-backed
    persistence (``<run_dir>/artifacts/`` with ``index.json`` for reload on resume).
    """

    def __init__(self, root_dir: str | Path | None = None) -> None:
        self._lock = threading.Lock()
        self._root_dir = Path(root_dir) if root_dir is not None else None
        self._index_path = self._root_dir / "index.json" if self._root_dir is not None else None
        self._refs: dict[str, ArtifactRef] = {}
        self._blobs: dict[str, bytes] = {}
        if self._root_dir is not None:
            self._root_dir.mkdir(parents=True, exist_ok=True)
            self._load_index()

    def _load_index(self) -> None:
        if self._index_path is None or not self._index_path.exists():
            return
        raw = json.loads(self._index_path.read_text(encoding="utf-8"))
        for ref_id, ref_data in raw.items():
            self._refs[ref_id] = ArtifactRef.model_validate(ref_data)

    def _save_index(self) -> None:
        if self._index_path is None:
            return
        payload = {ref_id: ref.model_dump() for ref_id, ref in self._refs.items()}
        encoded = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
        _atomic_write_bytes(self._index_path, encoded)

    @staticmethod
    def is_artifact_handle(value: Any) -> bool:
        """Return True when ``value`` is a compact ArtifactStore spill handle."""
        return (
            isinstance(value, dict)
            and _HANDLE_KEY in value
            and isinstance(value[_HANDLE_KEY], str)
        )

    @staticmethod
    def extract_ref_id(value: Any) -> str | None:
        """Extract ``ref_id`` from a spill handle, or return None."""
        if ArtifactStore.is_artifact_handle(value):
            return value[_HANDLE_KEY]
        return None

    @staticmethod
    def make_handle(ref: ArtifactRef) -> dict[str, Any]:
        """Build the compact JSON handle stored inline in place of spilled data."""
        return {
            _HANDLE_KEY: ref.ref_id,
            "byte_size": ref.byte_size,
            "mime_type": ref.mime_type,
            "preview": ref.preview,
        }

    def put_bytes(
        self,
        data: bytes,
        *,
        mime_type: str = "application/octet-stream",
        name: str | None = None,
        preview: str | None = None,
    ) -> ArtifactRef:
        """Store raw bytes content-addressed by SHA-256 and return an ArtifactRef."""
        _ = name  # Reserved for caller clarity; addressing is strictly content-based.
        digest = hashlib.sha256(data).hexdigest()
        ref_id = f"art_{digest[:16]}"

        with self._lock:
            existing = self._refs.get(ref_id)
            if existing is not None:
                if self._root_dir is None or (
                    existing.path is not None and Path(existing.path).exists()
                ):
                    return existing

            resolved_preview = preview if preview is not None else _make_preview(data)
            blob_path_str: str | None = None
            if self._root_dir is not None:
                blob_path = self._root_dir / ref_id
                _atomic_write_bytes(blob_path, data)
                blob_path_str = str(blob_path)
            else:
                self._blobs[ref_id] = bytes(data)

            ref = ArtifactRef(
                ref_id=ref_id,
                sha256=digest,
                byte_size=len(data),
                mime_type=mime_type,
                preview=resolved_preview,
                path=blob_path_str,
            )
            self._refs[ref_id] = ref
            self._save_index()
            return ref

    def put_text(
        self,
        text: str,
        *,
        mime_type: str = "text/plain",
        name: str | None = None,
    ) -> ArtifactRef:
        """Encode text as UTF-8 and store it in the ArtifactStore."""
        return self.put_bytes(text.encode("utf-8"), mime_type=mime_type, name=name)

    def put_json(self, obj: Any, *, name: str | None = None) -> ArtifactRef:
        """Serialize ``obj`` as deterministic UTF-8 JSON and store it."""
        serialized = json.dumps(obj, ensure_ascii=False, sort_keys=True)
        return self.put_bytes(
            serialized.encode("utf-8"),
            mime_type="application/json",
            name=name,
        )

    def get_bytes(self, ref_id: str) -> bytes:
        """Retrieve raw bytes for ``ref_id`` or raise KeyError if missing."""
        with self._lock:
            ref = self._refs.get(ref_id)
            if ref is None:
                raise KeyError(f"Unknown artifact ref: {ref_id}")
            if self._root_dir is None:
                return self._blobs[ref_id]
            blob_path = Path(ref.path) if ref.path is not None else (self._root_dir / ref_id)
        if not blob_path.exists():
            raise FileNotFoundError(f"Missing artifact blob for {ref_id}: {blob_path}")
        return blob_path.read_bytes()

    def get_text(self, ref_id: str) -> str:
        """Retrieve UTF-8 decoded text for ``ref_id``."""
        return self.get_bytes(ref_id).decode("utf-8")

    def get_json(self, ref_id: str) -> Any:
        """Retrieve and parse JSON stored under ``ref_id``."""
        return json.loads(self.get_text(ref_id))

    def read_slice(self, ref_id: str, offset: int = 0, limit: int = 1024) -> str:
        """Read a character slice ``[offset : offset + limit]`` from a text/JSON artifact."""
        if offset < 0 or limit < 0:
            raise ValueError("offset and limit must be non-negative")
        text = self.get_text(ref_id)
        return text[offset : offset + limit]

    def maybe_spill(
        self,
        value: Any,
        max_inline_bytes: int | None,
    ) -> tuple[Any, ArtifactRef | None]:
        """Spill ``value`` to the store if its serialized UTF-8 size exceeds ``max_inline_bytes``."""
        if value is None or max_inline_bytes is None or self.is_artifact_handle(value):
            return value, None

        if isinstance(value, str):
            raw_bytes = value.encode("utf-8")
            if len(raw_bytes) <= max_inline_bytes:
                return value, None
            ref = self.put_text(value)
            return self.make_handle(ref), ref

        if isinstance(value, bytes):
            if len(value) <= max_inline_bytes:
                return value, None
            ref = self.put_bytes(value)
            return self.make_handle(ref), ref

        serialized = json.dumps(value, ensure_ascii=False, sort_keys=True)
        if len(serialized.encode("utf-8")) <= max_inline_bytes:
            return value, None
        ref = self.put_json(value)
        return self.make_handle(ref), ref

    def list_refs(self) -> list[ArtifactRef]:
        """Return all registered ArtifactRef objects sorted by ref_id."""
        with self._lock:
            return [self._refs[k] for k in sorted(self._refs)]

    def get_ref(self, ref_id: str) -> ArtifactRef | None:
        """Return the ArtifactRef for ``ref_id``, or None if absent."""
        with self._lock:
            return self._refs.get(ref_id)


class CheckpointStore:
    """Atomic state snapshot and append-only event log persistence in ``<run_dir>``."""

    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir)
        self.state_path = self.run_dir / "state.json"
        self.events_path = self.run_dir / "events.jsonl"
        self._lock = threading.Lock()

    def save_state(self, snapshot: dict[str, Any]) -> Path:
        """Atomically persist ``snapshot`` to ``<run_dir>/state.json``."""
        encoded = json.dumps(snapshot, indent=2, ensure_ascii=False).encode("utf-8")
        with self._lock:
            _atomic_write_bytes(self.state_path, encoded)
        return self.state_path

    def load_state(self) -> dict[str, Any] | None:
        """Load ``<run_dir>/state.json`` if it exists, otherwise return None."""
        if not self.state_path.exists():
            return None
        return json.loads(self.state_path.read_text(encoding="utf-8"))

    def append_event(self, event: Event) -> None:
        """Append a single Event as a JSON line to ``<run_dir>/events.jsonl``."""
        line = event.model_dump_json() + "\n"
        with self._lock:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            with self.events_path.open("a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()

    def load_events(self) -> list[Event]:
        """Load all recorded Events from ``<run_dir>/events.jsonl``."""
        if not self.events_path.exists():
            return []
        events: list[Event] = []
        for raw_line in self.events_path.read_text(encoding="utf-8").splitlines():
            stripped = raw_line.strip()
            if stripped:
                events.append(Event.model_validate_json(stripped))
        return events


def _proc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_task_dirname(task_id: str) -> str:
    """Map an arbitrary task_id to a collision-free, traversal-safe directory name."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", task_id).lstrip(".")[:64]
    if cleaned != task_id or not cleaned:
        suffix = hashlib.sha256(task_id.encode("utf-8")).hexdigest()[:10]
        base = cleaned or "task"
        return f"{base}_{suffix}"
    return cleaned


def _validate_proc_filename(name: str) -> str:
    """Validate a single leaf filename inside a task's ``files/`` directory."""
    if not isinstance(name, str) or not name:
        raise ValueError("Proc filename must be a non-empty string")
    if "/" in name or "\\" in name or ".." in name or name.startswith("."):
        raise ValueError(f"Unsafe proc filename: {name!r}")
    if any(ord(ch) < 32 for ch in name):
        raise ValueError(f"Control characters are not allowed in proc filename: {name!r}")
    return name


def _preview_json_value(value: Any, max_chars: int = 400) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        text = value
    else:
        text = json.dumps(value, ensure_ascii=False, default=str)
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


class TaskProcHandle:
    """Task-scoped handle exposing write/read access to a single task's ProcStore frame."""

    def __init__(self, store: ProcStore, task_id: str, *, attempt: int = 0) -> None:
        self._store = store
        self.task_id = task_id
        self.attempt = attempt

    @property
    def store(self) -> ProcStore:
        """Underlying ProcStore instance."""
        return self._store

    def append(
        self,
        kind: str,
        data: dict[str, Any] | None = None,
        *,
        file_name: str | None = None,
        file_text: str | None = None,
    ) -> dict[str, Any]:
        """Append a structured log record for the current task and attempt."""
        return self._store.append_log(
            self.task_id,
            kind,
            data,
            attempt=self.attempt,
            file_name=file_name,
            file_text=file_text,
        )

    def write_text(self, name: str, text: str) -> str:
        """Write a validated UTF-8 text payload under ``files/<name>``."""
        return self._store.write_text(self.task_id, name, text)

    def write_json(self, name: str, obj: Any) -> str:
        """Write a validated JSON payload under ``files/<name>``."""
        return self._store.write_json(self.task_id, name, obj)


class ProcStore:
    """Thread-safe raw process-frame store (``<run_dir>/proc/`` or in-memory)."""

    def __init__(self, root_dir: str | Path | None = None, *, reset: bool = False) -> None:
        self._lock = threading.RLock()
        self._root_dir = Path(root_dir) if root_dir is not None else None
        self._index_path = self._root_dir / "index.jsonl" if self._root_dir is not None else None
        self._tasks_root = self._root_dir / "tasks" if self._root_dir is not None else None

        self._dir_map: dict[str, str] = {}
        self._task_order: list[str] = []
        self._index_seq = 0
        self._log_seqs: dict[str, int] = {}

        # In-memory parity storage (used when root_dir is None)
        self._mem_index: list[dict[str, Any]] = []
        self._mem_meta: dict[str, dict[str, Any]] = {}
        self._mem_outcomes: dict[str, dict[str, Any]] = {}
        self._mem_logs: dict[str, list[dict[str, Any]]] = {}
        self._mem_files: dict[str, dict[str, str]] = {}

        if self._root_dir is not None:
            if reset and self._root_dir.exists():
                if self._tasks_root is not None and self._tasks_root.exists():
                    shutil.rmtree(self._tasks_root, ignore_errors=True)
                if self._index_path is not None and self._index_path.exists():
                    self._index_path.unlink(missing_ok=True)
            self._root_dir.mkdir(parents=True, exist_ok=True)
            assert self._tasks_root is not None
            self._tasks_root.mkdir(parents=True, exist_ok=True)
            if not reset:
                self._load_existing()

    @property
    def root_dir(self) -> Path | None:
        """Root directory for disk-backed proc frames, or None if in-memory."""
        return self._root_dir

    def _load_existing(self) -> None:
        if self._root_dir is None or self._tasks_root is None:
            return
        if self._index_path is not None and self._index_path.exists():
            for raw_line in self._index_path.read_text(encoding="utf-8").splitlines():
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    rec = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                self._index_seq = max(self._index_seq, int(rec.get("seq", 0)))
                tid = rec.get("task_id")
                dname = rec.get("dir_name")
                if isinstance(tid, str):
                    if tid not in self._task_order:
                        self._task_order.append(tid)
                    if isinstance(dname, str) and dname:
                        self._dir_map[tid] = dname

        if self._tasks_root.exists():
            for child in sorted(self._tasks_root.iterdir()):
                if not child.is_dir():
                    continue
                meta_file = child / "meta.json"
                tid: str | None = None
                if meta_file.exists():
                    try:
                        meta = json.loads(meta_file.read_text(encoding="utf-8"))
                        if isinstance(meta.get("task_id"), str):
                            tid = meta["task_id"]
                            self._dir_map[tid] = child.name
                            if tid not in self._task_order:
                                self._task_order.append(tid)
                    except json.JSONDecodeError:
                        pass
                if tid is None:
                    for mapped_tid, mapped_dir in self._dir_map.items():
                        if mapped_dir == child.name:
                            tid = mapped_tid
                            break
                if tid is not None:
                    log_file = child / "log.jsonl"
                    max_seq = 0
                    if log_file.exists():
                        for raw_line in log_file.read_text(encoding="utf-8").splitlines():
                            stripped = raw_line.strip()
                            if not stripped:
                                continue
                            try:
                                entry = json.loads(stripped)
                                max_seq = max(max_seq, int(entry.get("seq", 0)))
                            except json.JSONDecodeError:
                                max_seq += 1
                    self._log_seqs[tid] = max(self._log_seqs.get(tid, 0), max_seq)

    def _ensure_dir_name(self, task_id: str) -> str:
        dname = self._dir_map.get(task_id)
        if dname is None:
            dname = _safe_task_dirname(task_id)
            self._dir_map[task_id] = dname
        if task_id not in self._task_order:
            self._task_order.append(task_id)
        return dname

    def task_dir(self, task_id: str) -> Path | None:
        """Return the task's directory under ``tasks/`` if disk-backed, else None."""
        if self._tasks_root is None:
            return None
        with self._lock:
            dname = self._ensure_dir_name(task_id)
            return self._tasks_root / dname

    def handle(self, task_id: str, *, attempt: int = 0) -> TaskProcHandle:
        """Return a task-scoped write handle for ``task_id`` and ``attempt``."""
        return TaskProcHandle(self, task_id, attempt=attempt)

    def record_meta(
        self,
        task_id: str,
        *,
        state: str,
        status: str,
        parent_id: str | None = None,
        depth: int = 0,
        depends_on: Sequence[str] = (),
        attempt: int = 0,
        input_preview: Any = None,
        metadata: dict[str, Any] | None = None,
        event: str = "meta",
    ) -> None:
        """Create or atomically update a task's ``meta.json`` and append to ``index.jsonl``."""
        now = _proc_now_iso()
        with self._lock:
            dname = self._ensure_dir_name(task_id)
            existing = self.read_meta(task_id)
            created_at = str(existing.get("created_at")) if existing and existing.get("created_at") else now
            meta_payload: dict[str, Any] = {
                "task_id": task_id,
                "dir_name": dname,
                "state": state,
                "status": status,
                "parent_id": parent_id,
                "depth": int(depth),
                "depends_on": list(depends_on),
                "attempt": int(attempt),
                "input_preview": (
                    input_preview
                    if isinstance(input_preview, str) or input_preview is None
                    else _preview_json_value(input_preview)
                ),
                "metadata": dict(metadata) if metadata is not None else (
                    dict(existing.get("metadata", {})) if existing else {}
                ),
                "created_at": created_at,
                "updated_at": now,
            }
            self._index_seq += 1
            index_entry = {
                "seq": self._index_seq,
                "ts": now,
                "task_id": task_id,
                "dir_name": dname,
                "state": state,
                "status": status,
                "parent_id": parent_id,
                "depth": int(depth),
                "attempt": int(attempt),
                "event": event,
            }

            if self._tasks_root is None:
                self._mem_meta[task_id] = meta_payload
                self._mem_index.append(index_entry)
            else:
                tdir = self._tasks_root / dname
                tdir.mkdir(parents=True, exist_ok=True)
                _atomic_write_bytes(
                    tdir / "meta.json",
                    json.dumps(meta_payload, indent=2, ensure_ascii=False, default=str).encode("utf-8"),
                )
                assert self._index_path is not None
                with self._index_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(index_entry, ensure_ascii=False, default=str) + "\n")
                    handle.flush()

    def record_outcome(
        self,
        task_id: str,
        *,
        status: str,
        attempt: int = 0,
        error: str | None = None,
        output_preview: Any = None,
    ) -> None:
        """Atomically persist a task's terminal ``outcome.json``."""
        now = _proc_now_iso()
        with self._lock:
            dname = self._ensure_dir_name(task_id)
            payload = {
                "task_id": task_id,
                "status": status,
                "attempt": int(attempt),
                "error": error,
                "output_preview": (
                    output_preview
                    if isinstance(output_preview, str) or output_preview is None
                    else _preview_json_value(output_preview)
                ),
                "updated_at": now,
            }
            if self._tasks_root is None:
                self._mem_outcomes[task_id] = payload
            else:
                tdir = self._tasks_root / dname
                tdir.mkdir(parents=True, exist_ok=True)
                _atomic_write_bytes(
                    tdir / "outcome.json",
                    json.dumps(payload, indent=2, ensure_ascii=False, default=str).encode("utf-8"),
                )

    def write_text(self, task_id: str, name: str, text: str) -> str:
        """Write a UTF-8 text payload into ``tasks/<dir>/files/<name>`` atomically."""
        safe_name = _validate_proc_filename(name)
        with self._lock:
            dname = self._ensure_dir_name(task_id)
            if self._tasks_root is None:
                self._mem_files.setdefault(task_id, {})[safe_name] = text
            else:
                files_dir = self._tasks_root / dname / "files"
                files_dir.mkdir(parents=True, exist_ok=True)
                _atomic_write_bytes(files_dir / safe_name, text.encode("utf-8"))
        return safe_name

    def write_json(self, task_id: str, name: str, obj: Any) -> str:
        """Serialize ``obj`` as formatted UTF-8 JSON and store under ``files/<name>``."""
        serialized = json.dumps(obj, indent=2, ensure_ascii=False, default=str)
        return self.write_text(task_id, name, serialized)

    def append_log(
        self,
        task_id: str,
        kind: str,
        data: dict[str, Any] | None = None,
        *,
        attempt: int = 0,
        file_name: str | None = None,
        file_text: str | None = None,
    ) -> dict[str, Any]:
        """Append an ordered structured event entry to ``tasks/<dir>/log.jsonl``."""
        now = _proc_now_iso()
        with self._lock:
            dname = self._ensure_dir_name(task_id)
            stored_file_ref: str | None = None
            if file_name is not None:
                safe_name = _validate_proc_filename(file_name)
                if file_text is not None:
                    self.write_text(task_id, safe_name, file_text)
                stored_file_ref = safe_name

            next_seq = self._log_seqs.get(task_id, 0) + 1
            self._log_seqs[task_id] = next_seq
            entry: dict[str, Any] = {
                "seq": next_seq,
                "ts": now,
                "attempt": int(attempt),
                "kind": kind,
                "data": dict(data) if data else {},
                "file_ref": stored_file_ref,
            }
            if self._tasks_root is None:
                self._mem_logs.setdefault(task_id, []).append(entry)
            else:
                tdir = self._tasks_root / dname
                tdir.mkdir(parents=True, exist_ok=True)
                line = json.dumps(entry, ensure_ascii=False, default=str) + "\n"
                with (tdir / "log.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(line)
                    handle.flush()
            return entry

    def read_meta(self, task_id: str) -> dict[str, Any] | None:
        """Read ``meta.json`` for ``task_id``, or return None if unknown."""
        with self._lock:
            if self._tasks_root is None:
                meta = self._mem_meta.get(task_id)
                return dict(meta) if meta is not None else None
            dname = self._dir_map.get(task_id)
            if dname is None:
                candidate = _safe_task_dirname(task_id)
                if (self._tasks_root / candidate / "meta.json").exists():
                    dname = candidate
                    self._dir_map[task_id] = dname
                else:
                    return None
            meta_file = self._tasks_root / dname / "meta.json"
            if not meta_file.exists():
                return None
            return json.loads(meta_file.read_text(encoding="utf-8"))

    def read_outcome(self, task_id: str) -> dict[str, Any] | None:
        """Read ``outcome.json`` for ``task_id``, or return None if absent."""
        with self._lock:
            if self._tasks_root is None:
                out = self._mem_outcomes.get(task_id)
                return dict(out) if out is not None else None
            dname = self._dir_map.get(task_id)
            if dname is None:
                return None
            out_file = self._tasks_root / dname / "outcome.json"
            if not out_file.exists():
                return None
            return json.loads(out_file.read_text(encoding="utf-8"))

    def read_log(
        self,
        task_id: str,
        *,
        attempt: int | None = None,
        kinds: Sequence[str] | None = None,
        offset: int = 0,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        """Read log entries for ``task_id`` filtered optionally by ``attempt`` and ``kinds``."""
        if offset < 0 or limit < 0:
            raise ValueError("offset and limit must be non-negative")
        allowed_kinds = set(kinds) if kinds is not None else None
        with self._lock:
            entries: list[dict[str, Any]] = []
            if self._tasks_root is None:
                raw_entries = self._mem_logs.get(task_id, ())
                for item in raw_entries:
                    entries.append(dict(item))
            else:
                dname = self._dir_map.get(task_id)
                if dname is None:
                    return []
                log_file = self._tasks_root / dname / "log.jsonl"
                if not log_file.exists():
                    return []
                for raw_line in log_file.read_text(encoding="utf-8").splitlines():
                    stripped = raw_line.strip()
                    if not stripped:
                        continue
                    try:
                        entries.append(json.loads(stripped))
                    except json.JSONDecodeError:
                        continue

        filtered: list[dict[str, Any]] = []
        for entry in entries:
            if attempt is not None and entry.get("attempt") != attempt:
                continue
            if allowed_kinds is not None and entry.get("kind") not in allowed_kinds:
                continue
            filtered.append(entry)
        return filtered[offset : offset + limit]

    def list_files(self, task_id: str) -> list[dict[str, Any]]:
        """List files stored under ``files/`` for ``task_id``."""
        with self._lock:
            if self._tasks_root is None:
                fmap = self._mem_files.get(task_id, {})
                return [
                    {"name": fname, "byte_size": len(content.encode("utf-8"))}
                    for fname, content in sorted(fmap.items())
                ]
            dname = self._dir_map.get(task_id)
            if dname is None:
                return []
            files_dir = self._tasks_root / dname / "files"
            if not files_dir.exists():
                return []
            return [
                {"name": p.name, "byte_size": p.stat().st_size}
                for p in sorted(files_dir.iterdir())
                if p.is_file()
            ]

    def _read_raw_file_text(self, task_id: str, name: str) -> str:
        safe_name = _validate_proc_filename(name)
        with self._lock:
            if self._tasks_root is None:
                fmap = self._mem_files.get(task_id, {})
                if safe_name not in fmap:
                    raise FileNotFoundError(f"Unknown proc file {safe_name!r} for task {task_id!r}")
                return fmap[safe_name]
            dname = self._dir_map.get(task_id)
            if dname is None:
                raise FileNotFoundError(f"Unknown task {task_id!r}")
            fpath = self._tasks_root / dname / "files" / safe_name
            if not fpath.is_file():
                raise FileNotFoundError(f"Unknown proc file {safe_name!r} for task {task_id!r}")
            return fpath.read_text(encoding="utf-8", errors="replace")

    def read_file_slice(
        self,
        task_id: str,
        name: str,
        *,
        offset: int = 0,
        limit: int = 4000,
    ) -> dict[str, Any]:
        """Read a character slice from a stored file under ``files/<name>``."""
        if offset < 0 or limit < 0:
            raise ValueError("offset and limit must be non-negative")
        text = self._read_raw_file_text(task_id, name)
        total = len(text)
        chunk = text[offset : offset + limit]
        return {
            "name": _validate_proc_filename(name),
            "offset": offset,
            "limit": limit,
            "total_chars": total,
            "truncated": (offset + len(chunk)) < total,
            "text": chunk,
        }

    def list_tasks(
        self,
        *,
        status: str | None = None,
        state: str | None = None,
        limit: int | None = None,
        newest_first: bool = True,
    ) -> list[dict[str, Any]]:
        """List recorded task summaries optionally filtered by ``status`` and/or ``state``."""
        with self._lock:
            ordered_ids = list(reversed(self._task_order)) if newest_first else list(self._task_order)

        results: list[dict[str, Any]] = []
        for tid in ordered_ids:
            meta = self.read_meta(tid)
            if meta is None:
                continue
            if status is not None and meta.get("status") != status:
                continue
            if state is not None and meta.get("state") != state:
                continue
            outcome = self.read_outcome(tid)
            summary = dict(meta)
            if outcome is not None:
                summary["outcome_error"] = outcome.get("error")
                summary["output_preview"] = outcome.get("output_preview")
            results.append(summary)
            if limit is not None and len(results) >= limit:
                break
        return results

    def search_text(
        self,
        query: str,
        *,
        task_ids: Sequence[str] | None = None,
        state: str | None = None,
        max_hits: int = 20,
        snippet_chars: int = 240,
        max_bytes_per_file: int = 256_000,
    ) -> list[dict[str, Any]]:
        """Case-insensitive substring search across task metadata, outcomes, logs, and files."""
        q = query.strip()
        if not q or max_hits <= 0:
            return []
        q_lower = q.lower()

        if task_ids is not None:
            candidate_ids = list(task_ids)
        else:
            with self._lock:
                candidate_ids = list(reversed(self._task_order))

        hits: list[dict[str, Any]] = []

        def _extract_snippet(text: str) -> str | None:
            idx = text.lower().find(q_lower)
            if idx < 0:
                return None
            half = max(20, (snippet_chars - len(q)) // 2)
            start = max(0, idx - half)
            end = min(len(text), idx + len(q) + half)
            prefix = "..." if start > 0 else ""
            suffix = "..." if end < len(text) else ""
            return prefix + " ".join(text[start:end].split()) + suffix

        for tid in candidate_ids:
            meta = self.read_meta(tid)
            if meta is None:
                continue
            if state is not None and meta.get("state") != state:
                continue

            meta_text = json.dumps(meta, ensure_ascii=False, default=str)
            snippet = _extract_snippet(meta_text)
            if snippet is not None:
                hits.append(
                    {
                        "task_id": tid,
                        "source": "meta.json",
                        "line_or_seq": 0,
                        "attempt": meta.get("attempt", 0),
                        "snippet": snippet,
                    }
                )
                if len(hits) >= max_hits:
                    return hits

            outcome = self.read_outcome(tid)
            if outcome is not None:
                out_text = json.dumps(outcome, ensure_ascii=False, default=str)
                snippet = _extract_snippet(out_text)
                if snippet is not None:
                    hits.append(
                        {
                            "task_id": tid,
                            "source": "outcome.json",
                            "line_or_seq": 0,
                            "attempt": outcome.get("attempt", 0),
                            "snippet": snippet,
                        }
                    )
                    if len(hits) >= max_hits:
                        return hits

            for entry in self.read_log(tid, offset=0, limit=1000):
                line_text = json.dumps(entry, ensure_ascii=False, default=str)
                snippet = _extract_snippet(line_text)
                if snippet is not None:
                    hits.append(
                        {
                            "task_id": tid,
                            "source": "log.jsonl",
                            "line_or_seq": entry.get("seq", 0),
                            "attempt": entry.get("attempt", 0),
                            "snippet": snippet,
                        }
                    )
                    if len(hits) >= max_hits:
                        return hits

            for fmeta in self.list_files(tid):
                fname = str(fmeta["name"])
                try:
                    raw = self._read_raw_file_text(tid, fname)
                except OSError:
                    continue
                if len(raw.encode("utf-8", errors="replace")) > max_bytes_per_file:
                    raw = raw[:max_bytes_per_file]
                snippet = _extract_snippet(raw)
                if snippet is not None:
                    hits.append(
                        {
                            "task_id": tid,
                            "source": f"files/{fname}",
                            "line_or_seq": 0,
                            "attempt": meta.get("attempt", 0),
                            "snippet": snippet,
                        }
                    )
                    if len(hits) >= max_hits:
                        return hits

        return hits
