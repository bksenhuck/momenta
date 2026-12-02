"""Utilities shared by the analyzers."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from momenta.core.models import CommentCollection


@dataclass(frozen=True, slots=True)
class CommentEntry:
    """Flat view of a comment or reply."""

    id: str
    author_id: str
    text: str
    like_count: int
    reply_count: int  # 0 for replies
    is_reply: bool
    parent_id: str | None


class CommentIndex:
    """Immutable index of comments + replies by id."""

    def __init__(self, collection: CommentCollection) -> None:
        entries: dict[str, CommentEntry] = {}
        for c in collection.comments:
            entries[c.id] = CommentEntry(
                c.id, c.author_id, c.text, c.like_count, c.reply_count, False, None
            )
            for r in c.replies:
                entries[r.id] = CommentEntry(r.id, r.author_id, r.text, r.like_count, 0, True, c.id)
        self._entries = entries
        self._replies_by_parent: dict[str, list[CommentEntry]] = {}
        for e in entries.values():
            if e.parent_id:
                self._replies_by_parent.setdefault(e.parent_id, []).append(e)

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[CommentEntry]:
        return iter(self._entries.values())

    def get(self, comment_id: str) -> CommentEntry | None:
        return self._entries.get(comment_id)

    def replies_of(self, comment_id: str) -> list[CommentEntry]:
        return list(self._replies_by_parent.get(comment_id, []))


def format_seconds(seconds: float) -> str:
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}"
