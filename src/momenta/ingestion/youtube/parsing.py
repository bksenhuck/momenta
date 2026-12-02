"""Conversion of YouTube Data API v3 payloads into domain models.

Pure functions: easy to test with JSON fixtures, no network.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

from momenta.core.models import Channel, Comment, CommentReply, Playlist, Video

_ISO_DURATION = re.compile(
    r"^P(?:(?P<d>\d+)D)?(?:T(?:(?P<h>\d+)H)?(?:(?P<m>\d+)M)?(?:(?P<s>\d+(?:\.\d+)?)S)?)?$"
)


def parse_iso8601_duration(value: str) -> int:
    """'PT1H2M3S' -> 3723. 'P0D' (lives/estreias) -> 0."""
    match = _ISO_DURATION.match(value or "")
    if not match:
        raise ValueError(f"invalid ISO-8601 duration: {value!r}")
    d, h, m, s = (match.group(k) for k in ("d", "h", "m", "s"))
    return int(d or 0) * 86400 + int(h or 0) * 3600 + int(m or 0) * 60 + int(float(s or 0))


def _dt(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _int(value: Any) -> int | None:
    return int(value) if value is not None else None


def parse_channel(item: dict[str, Any]) -> Channel:
    thumbs: dict[str, Any] = item["snippet"].get("thumbnails", {})
    thumb: dict[str, Any] = next(
        (thumbs[k] for k in ("medium", "high", "default") if k in thumbs), {}
    )
    return Channel(
        id=item["id"],
        title=item["snippet"]["title"],
        description=item["snippet"].get("description", ""),
        thumbnail_url=thumb.get("url", ""),
        uploads_playlist_id=item["contentDetails"]["relatedPlaylists"]["uploads"],
    )


def parse_playlist(item: dict[str, Any]) -> Playlist:
    snippet = item["snippet"]
    return Playlist(
        id=item["id"],
        title=snippet["title"],
        channel_id=snippet["channelId"],
        channel_title=snippet.get("channelTitle", ""),
    )


def parse_video(item: dict[str, Any]) -> Video:
    snippet, stats = item["snippet"], item.get("statistics", {})
    return Video(
        id=item["id"],
        channel_id=snippet["channelId"],
        title=snippet["title"],
        published_at=_dt(snippet["publishedAt"]),
        duration_seconds=parse_iso8601_duration(item["contentDetails"]["duration"]),
        view_count=_int(stats.get("viewCount")),
        like_count=_int(stats.get("likeCount")),
        comment_count=_int(stats.get("commentCount")),
        privacy_status=item.get("status", {}).get("privacyStatus", "public"),
    )


def is_regular_upload(item: dict[str, Any]) -> bool:
    """Exclude ongoing/scheduled live streams (duration still undefined)."""
    return bool(item["snippet"].get("liveBroadcastContent", "none") == "none")


def _author(snippet: dict[str, Any]) -> tuple[str, str]:
    name = snippet.get("authorDisplayName", "")
    channel = (snippet.get("authorChannelId") or {}).get("value")
    # No channel (rare): use the display name as identity - worse for author dedup.
    return (channel or f"name:{name}"), name


def _text(snippet: dict[str, Any]) -> str:
    # textOriginal is plain text; textDisplay may contain HTML (timestamp links).
    return snippet.get("textOriginal") or snippet.get("textDisplay") or ""


def parse_reply(item: dict[str, Any]) -> CommentReply:
    s = item["snippet"]
    author_id, author_name = _author(s)
    return CommentReply(
        id=item["id"],
        parent_id=s["parentId"],
        author_id=author_id,
        author_name=author_name,
        text=_text(s),
        like_count=int(s.get("likeCount", 0)),
        published_at=_dt(s["publishedAt"]),
    )


def parse_thread(item: dict[str, Any]) -> Comment:
    top = item["snippet"]["topLevelComment"]
    s = top["snippet"]
    author_id, author_name = _author(s)
    replies = tuple(parse_reply(r) for r in (item.get("replies") or {}).get("comments", []))
    return Comment(
        id=top["id"],
        video_id=s.get("videoId") or item["snippet"]["videoId"],
        author_id=author_id,
        author_name=author_name,
        text=_text(s),
        like_count=int(s.get("likeCount", 0)),
        reply_count=int(item["snippet"].get("totalReplyCount", 0)),
        published_at=_dt(s["publishedAt"]),
        replies=tuple(sorted(replies, key=lambda r: r.published_at)),
    )
