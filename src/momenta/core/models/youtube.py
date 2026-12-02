"""Source entities: channel, video, comments and replies."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime

from pydantic import Field

from momenta.core.models.base import DomainModel


class Channel(DomainModel):
    id: str
    title: str
    uploads_playlist_id: str
    description: str = ""
    thumbnail_url: str = ""  # channel avatar (yt3.ggpht.com)


class Playlist(DomainModel):
    id: str
    title: str
    channel_id: str
    channel_title: str = ""


class Video(DomainModel):
    id: str
    channel_id: str
    title: str
    published_at: datetime
    duration_seconds: int = Field(ge=0)
    view_count: int | None = None
    like_count: int | None = None
    comment_count: int | None = None
    privacy_status: str = "public"

    @property
    def url(self) -> str:
        return f"https://www.youtube.com/watch?v={self.id}"

    def url_at(self, seconds: float) -> str:
        return f"{self.url}&t={int(seconds)}s"


class CommentReply(DomainModel):
    id: str
    parent_id: str
    author_id: str
    author_name: str
    text: str
    like_count: int = Field(ge=0, default=0)
    published_at: datetime


class Comment(DomainModel):
    """Top-level comment with the replies actually collected.

    ``reply_count`` is the total reported by the API; ``replies`` may hold fewer
    items when reply collection was limited (see ``replies_complete``).
    """

    id: str
    video_id: str
    author_id: str
    author_name: str
    text: str
    like_count: int = Field(ge=0, default=0)
    reply_count: int = Field(ge=0, default=0)
    published_at: datetime
    replies: tuple[CommentReply, ...] = ()

    @property
    def replies_complete(self) -> bool:
        return len(self.replies) >= self.reply_count

    def iter_texts(self) -> Iterator[tuple[str, str, str, bool]]:
        """Iterate ``(id, author_id, text, is_reply)`` over the comment and its replies."""
        yield self.id, self.author_id, self.text, False
        for reply in self.replies:
            yield reply.id, reply.author_id, reply.text, True


class CommentCollection(DomainModel):
    """Comment collection of one video, with coverage metadata."""

    video_id: str
    comments: tuple[Comment, ...]
    comments_disabled: bool = False
    order: str = "relevance"
    truncated: bool = False  # comment limit reached
    reported_total: int | None = None  # statistics.commentCount, when available
