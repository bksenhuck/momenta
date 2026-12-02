"""YouTube Data API v3 adapter (implements ``YouTubeGateway``).

Quota costs (units): channels.list=1, playlists.list=1, playlistItems.list=1, videos.list=1,
commentThreads.list=1, comments.list=1. Default daily quota: 10,000.

Known limitations (see docs/youtube-collection.md):
* The API does not guarantee *all* comments; with ``order=relevance`` the
  sample is biased toward popular comments (which suits this use case, but is
  not an unbiased sample).
* ``commentThreads`` embeds at most 5 replies per thread; the rest requires
  ``comments.list?parentId=`` (extra quota cost).
* Comments held for review / spam are not returned.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import httpx

from momenta.core.exceptions import (
    CommentsDisabledError,
    ExternalServiceError,
    QuotaExceededError,
    ResourceNotFoundError,
    TransientServiceError,
)
from momenta.core.models import Channel, Comment, CommentCollection, Playlist, Video
from momenta.infrastructure.http import TRANSIENT_STATUS, with_retries
from momenta.infrastructure.logging import get_logger, register_secret
from momenta.ingestion.youtube.config import CollectionConfig
from momenta.ingestion.youtube.parsing import (
    is_regular_upload,
    parse_channel,
    parse_playlist,
    parse_reply,
    parse_thread,
    parse_video,
)

API_BASE = "https://www.googleapis.com/youtube/v3"
log = get_logger(__name__)


class QuotaTracker:
    """Counts spent units and blocks before exceeding the local budget."""

    def __init__(self, budget: int) -> None:
        self.budget = budget
        self.used = 0

    def charge(self, units: int = 1) -> None:
        if self.used + units > self.budget:
            raise QuotaExceededError(
                f"local quota budget reached ({self.used}/{self.budget} units)"
            )
        self.used += units


class YouTubeDataApiClient:
    def __init__(
        self,
        api_key: str,
        config: CollectionConfig,
        http: httpx.Client,
        *,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        register_secret(api_key)
        self._key = api_key
        self._config = config
        self._http = http
        self._sleep = sleep
        self.quota = QuotaTracker(config.quota_budget)

    # ------------------------------------------------------------------ low level

    def _get(self, resource: str, params: dict[str, Any]) -> dict[str, Any]:
        def call() -> dict[str, Any]:
            self.quota.charge(1)
            resp = self._http.get(f"{API_BASE}/{resource}", params={**params, "key": self._key})
            if resp.status_code == 200:
                data: dict[str, Any] = resp.json()
                return data
            raise self._classify(resp, resource)

        kwargs: dict[str, Any] = {
            "max_attempts": self._config.max_attempts,
            "description": f"youtube.{resource}",
        }
        if self._sleep is not None:
            kwargs["sleep"] = self._sleep
        return with_retries(call, **kwargs)

    @staticmethod
    def _classify(resp: httpx.Response, resource: str) -> ExternalServiceError:
        try:
            err = resp.json().get("error", {})
        except ValueError:
            err = {}
        reasons = {e.get("reason") for e in err.get("errors", [])}
        message = (
            f"youtube.{resource} HTTP {resp.status_code}: {err.get('message', resp.text[:200])}"
        )
        if reasons & {"quotaExceeded", "dailyLimitExceeded"}:
            return QuotaExceededError(message)
        if reasons & {"rateLimitExceeded", "userRateLimitExceeded", "backendError"}:
            return TransientServiceError(message)
        if "commentsDisabled" in reasons:
            return CommentsDisabledError(message)
        if resp.status_code == 404 or reasons & {
            "videoNotFound",
            "channelNotFound",
            "playlistNotFound",
        }:
            return ResourceNotFoundError(message)
        if resp.status_code in TRANSIENT_STATUS:
            return TransientServiceError(message)
        return ExternalServiceError(message)

    def _paginate(
        self, resource: str, params: dict[str, Any], max_items: int | None = None
    ) -> Iterator[dict[str, Any]]:
        token: str | None = None
        count = 0
        while True:
            page = self._get(resource, {**params, **({"pageToken": token} if token else {})})
            for item in page.get("items", []):
                yield item
                count += 1
                if max_items is not None and count >= max_items:
                    return
            token = page.get("nextPageToken")
            if not token:
                return

    # ------------------------------------------------------------------ gateway

    def get_channel(self, channel_id: str) -> Channel:
        data = self._get("channels", {"part": "snippet,contentDetails", "id": channel_id})
        items = data.get("items", [])
        if not items:
            raise ResourceNotFoundError(f"channel not found: {channel_id}")
        return parse_channel(items[0])

    def list_videos(
        self, channel: Channel, limit: int, min_duration_seconds: int = 0
    ) -> list[Video]:
        """Most recent public videos of the channel, up to ``limit`` valid episodes."""
        return self.list_playlist_videos(channel.uploads_playlist_id, limit, min_duration_seconds)

    def get_playlist(self, playlist_id: str) -> Playlist:
        data = self._get("playlists", {"part": "snippet", "id": playlist_id})
        items = data.get("items", [])
        if not items:
            raise ResourceNotFoundError(f"playlist not found (or private): {playlist_id}")
        return parse_playlist(items[0])

    def list_playlist_videos(
        self, playlist_id: str, limit: int | None = None, min_duration_seconds: int = 0
    ) -> list[Video]:
        """Public videos of the playlist in playlist order, up to ``limit`` (None = all)."""
        videos: list[Video] = []
        batch: list[str] = []
        pending = self._paginate(
            "playlistItems",
            {"part": "contentDetails", "playlistId": playlist_id, "maxResults": 50},
        )
        for item in pending:
            batch.append(item["contentDetails"]["videoId"])
            if len(batch) == 50:
                videos += self._fetch_video_batch(batch, min_duration_seconds)
                batch = []
                if limit is not None and len(videos) >= limit:
                    break
        if batch and (limit is None or len(videos) < limit):
            videos += self._fetch_video_batch(batch, min_duration_seconds)
        return videos[:limit]

    def get_videos(self, video_ids: list[str]) -> list[Video]:
        """Metadata of specific videos (no duration filter)."""
        out: list[Video] = []
        for i in range(0, len(video_ids), 50):
            out += self._fetch_video_batch(video_ids[i : i + 50], 0)
        return out

    def _fetch_video_batch(self, ids: list[str], min_duration: int) -> list[Video]:
        data = self._get(
            "videos",
            {"part": "snippet,contentDetails,statistics,status", "id": ",".join(ids)},
        )
        found = {it["id"]: it for it in data.get("items", [])}
        out: list[Video] = []
        for vid in ids:  # keep playlist order (uploads: most recent first)
            item = found.get(vid)
            if item is None:
                log.info("video unavailable (removed/private)", extra={"video_id": vid})
                continue
            if not is_regular_upload(item):
                continue
            video = parse_video(item)
            if video.privacy_status != "public" or video.duration_seconds < min_duration:
                continue
            out.append(video)
        return out

    def get_comments(self, video: Video, max_comments: int) -> CommentCollection:
        cfg = self._config
        comments: list[Comment] = []
        try:
            for item in self._paginate(
                "commentThreads",
                {
                    "part": "snippet,replies",
                    "videoId": video.id,
                    "maxResults": 100,
                    "order": cfg.comment_order,
                    "textFormat": "plainText",
                },
                max_items=max_comments,
            ):
                comments.append(parse_thread(item))
        except CommentsDisabledError:
            log.info("comments disabled", extra={"video_id": video.id})
            return CommentCollection(
                video_id=video.id, comments=(), comments_disabled=True, order=cfg.comment_order
            )

        if cfg.fetch_all_replies:
            comments = self._complete_replies(comments)

        return CommentCollection(
            video_id=video.id,
            comments=tuple(comments),
            order=cfg.comment_order,
            truncated=len(comments) >= max_comments,
            reported_total=video.comment_count,
        )

    def _complete_replies(self, comments: list[Comment]) -> list[Comment]:
        """Fetch replies beyond the embedded ones, prioritizing threads with more replies."""
        cfg = self._config
        incomplete = sorted(
            (c for c in comments if not c.replies_complete),
            key=lambda c: c.reply_count,
            reverse=True,
        )[: cfg.max_reply_threads_per_video]
        replaced: dict[str, Comment] = {}
        for c in incomplete:
            try:
                replies = [
                    parse_reply(it)
                    for it in self._paginate(
                        "comments",
                        {
                            "part": "snippet",
                            "parentId": c.id,
                            "maxResults": 100,
                            "textFormat": "plainText",
                        },
                        max_items=cfg.max_replies_per_thread,
                    )
                ]
            except ResourceNotFoundError:
                continue
            replaced[c.id] = c.model_copy(
                update={"replies": tuple(sorted(replies, key=lambda r: r.published_at))}
            )
        return [replaced.get(c.id, c) for c in comments]
