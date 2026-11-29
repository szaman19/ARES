"""JSONL-backed keyword, tag, and hierarchical rollup NoteIndex implementation."""

from __future__ import annotations

import re
import threading
from pathlib import Path

from ares.ext.memory.base import Note, NoteHit

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _tokenize(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


class JsonlNoteIndex:
    """Thread-safe persistent (or in-memory) NoteIndex backed by a JSONL log."""

    def __init__(self, path: str | Path | None = None) -> None:
        self._lock = threading.Lock()
        self._path = Path(path) if path is not None else None
        self._notes: dict[str, Note] = {}
        self._order: dict[str, int] = {}
        self._seq = 0
        if self._path is not None and self._path.exists():
            self._load()

    @property
    def path(self) -> Path | None:
        """Return the backing JSONL file path, or None if in-memory."""
        return self._path

    def _load(self) -> None:
        if self._path is None or not self._path.exists():
            return
        for raw_line in self._path.read_text(encoding="utf-8").splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            note = Note.model_validate_json(stripped)
            self._seq += 1
            self._notes[note.note_id] = note
            self._order[note.note_id] = self._seq

    def _append_notes(self, notes: list[Note]) -> None:
        if self._path is None or not notes:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = "".join(n.model_dump_json() + "\n" for n in notes)
        with self._path.open("a", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()

    def put(self, note: Note) -> Note:
        """Store or update ``note`` and append it to the JSONL log when file-backed."""
        stored = note.model_copy(deep=True)
        with self._lock:
            self._seq += 1
            self._notes[stored.note_id] = stored
            self._order[stored.note_id] = self._seq
            self._append_notes([stored])
        return stored.model_copy(deep=True)

    def get(self, note_id: str) -> Note | None:
        """Return a copy of the note for ``note_id``, or None if missing."""
        with self._lock:
            found = self._notes.get(note_id)
            return found.model_copy(deep=True) if found is not None else None

    def search(
        self,
        query: str,
        *,
        tags: list[str] | None = None,
        limit: int = 5,
    ) -> list[NoteHit]:
        """Search notes by weighted keyword overlap and optional tag filter."""
        if limit <= 0:
            return []

        required_tags = {t.lower() for t in tags} if tags else set()
        query_terms = _tokenize(query)

        with self._lock:
            candidates = list(self._notes.values())
            order_map = dict(self._order)

        scored: list[tuple[float, int, str, Note]] = []
        for note in candidates:
            note_tags_lower = {t.lower() for t in note.tags}
            if required_tags and not required_tags.issubset(note_tags_lower):
                continue

            if not query_terms:
                score = 1.0
            else:
                title_tokens = _tokenize(note.title)
                tag_tokens: set[str] = set()
                for tag in note.tags:
                    tag_tokens.update(_tokenize(tag))
                summary_tokens = _tokenize(note.summary)

                raw_score = (
                    3.0 * len(query_terms & title_tokens)
                    + 2.0 * len(query_terms & tag_tokens)
                    + 1.0 * len(query_terms & summary_tokens)
                )
                if raw_score <= 0.0:
                    continue
                score = raw_score / len(query_terms)

            scored.append((score, order_map.get(note.note_id, 0), note.note_id, note))

        scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
        return [
            NoteHit(note=item[3].model_copy(deep=True), score=round(item[0], 6))
            for item in scored[:limit]
        ]

    def rollup(self, note_ids: list[str], summary_note: Note) -> Note:
        """Store ``summary_note`` and set ``parent_note_id`` on each referenced child note."""
        summary = summary_note.model_copy(deep=True)
        with self._lock:
            to_append: list[Note] = []
            self._seq += 1
            self._notes[summary.note_id] = summary
            self._order[summary.note_id] = self._seq
            to_append.append(summary)

            for nid in note_ids:
                child = self._notes.get(nid)
                if child is None or nid == summary.note_id:
                    continue
                updated = child.model_copy(update={"parent_note_id": summary.note_id})
                self._seq += 1
                self._notes[nid] = updated
                self._order[nid] = self._seq
                to_append.append(updated)

            self._append_notes(to_append)

        return summary.model_copy(deep=True)

    def count(self) -> int:
        """Return the number of distinct notes currently stored."""
        with self._lock:
            return len(self._notes)

    def all_notes(self) -> list[Note]:
        """Return all notes ordered from oldest to newest update."""
        with self._lock:
            ordered = sorted(
                self._notes.values(),
                key=lambda n: (self._order.get(n.note_id, 0), n.note_id),
            )
            return [n.model_copy(deep=True) for n in ordered]
