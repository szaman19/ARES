"""Searchable multi-layer note and RAG memory contracts for ARES L2 extensions."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field


class Note(BaseModel):
    """Compact cross-branch discovery record layered over ArtifactStore."""

    note_id: str
    title: str
    summary: str
    tags: list[str] = Field(default_factory=list)
    task_id: str | None = None
    parent_note_id: str | None = None
    artifact_refs: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class NoteHit(BaseModel):
    """Search result pairing a Note with its relevance score."""

    note: Note
    score: float


@runtime_checkable
class NoteIndex(Protocol):
    """Protocol for bounded-context note storage, retrieval, and hierarchical rollups."""

    def put(self, note: Note) -> Note:
        """Store or update a note in the index."""
        ...

    def get(self, note_id: str) -> Note | None:
        """Fetch a note by ID, or return None if absent."""
        ...

    def search(
        self,
        query: str,
        *,
        tags: list[str] | None = None,
        limit: int = 5,
    ) -> list[NoteHit]:
        """Return up to ``limit`` matching notes ordered by relevance."""
        ...

    def rollup(self, note_ids: list[str], summary_note: Note) -> Note:
        """Store ``summary_note`` and link ``note_ids`` to it via ``parent_note_id``."""
        ...
