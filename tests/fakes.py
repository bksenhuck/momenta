"""Test doubles for the external ports (no network)."""

from __future__ import annotations

from momenta.core.exceptions import ResourceNotFoundError
from momenta.core.models import (
    Channel,
    CommentCollection,
    HeatmapPoint,
    ReplayHeatmap,
    Transcript,
    Video,
)


class FakeGateway:
    def __init__(
        self,
        channel: Channel,
        videos: list[Video],
        comments: dict[str, CommentCollection],
    ) -> None:
        self.channel = channel
        self.videos = videos
        self.comments = comments
        self.calls: list[str] = []

    def get_channel(self, channel_id: str) -> Channel:
        self.calls.append(f"channel:{channel_id}")
        if channel_id != self.channel.id:
            raise ResourceNotFoundError(channel_id)
        return self.channel

    def list_videos(
        self, channel: Channel, limit: int, min_duration_seconds: int = 0
    ) -> list[Video]:
        self.calls.append("list_videos")
        return [v for v in self.videos if v.duration_seconds >= min_duration_seconds][:limit]

    def get_videos(self, video_ids: list[str]) -> list[Video]:
        self.calls.append("get_videos")
        return [v for v in self.videos if v.id in video_ids]

    def get_comments(self, video: Video, max_comments: int) -> CommentCollection:
        self.calls.append(f"comments:{video.id}")
        return self.comments[video.id]


class FakeTranscriptProvider:
    def __init__(self, transcripts: dict[str, Transcript], name: str = "fake") -> None:
        self._t = transcripts
        self._name = name
        self.calls = 0

    @property
    def name(self) -> str:
        return self._name

    def fetch(self, video: Video) -> Transcript | None:
        self.calls += 1
        return self._t.get(video.id)


class FakeReplayProvider:
    def __init__(self, curves: dict[str, list[float]]) -> None:
        self._curves = curves
        self.calls = 0

    @property
    def name(self) -> str:
        return "fake-replay"

    def fetch_heatmap(self, video: Video) -> ReplayHeatmap | None:
        self.calls += 1
        values = self._curves.get(video.id)
        if values is None:
            return None
        w = video.duration_seconds / len(values)
        return ReplayHeatmap(
            video_id=video.id,
            source=self.name,
            points=tuple(
                HeatmapPoint(start=i * w, end=(i + 1) * w, intensity=v)
                for i, v in enumerate(values)
            ),
        )
