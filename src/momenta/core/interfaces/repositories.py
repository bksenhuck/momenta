"""Persistence ports for the SQLite index and run history.

Step results (comments, transcripts, analyses) are stored as JSON files by
``momenta.extraction.store.VideoStore``; these protocols cover only what stays
relational.
"""

from __future__ import annotations

from datetime import datetime
from typing import Protocol

from momenta.core.models import Channel, DomainModel, Video


class StageRun(DomainModel):
    id: int | None = None
    video_id: str  # also holds a channel id for the "discover" stage
    stage: str
    status: str  # running | done | skipped | failed
    fingerprint: str | None = None
    started_at: datetime
    finished_at: datetime | None = None
    duration_s: float | None = None
    records: int | None = None
    error: str | None = None


class ChannelRepository(Protocol):
    def save_channel(self, channel: Channel) -> None: ...

    def get_channel(self, channel_id: str) -> Channel | None: ...


class VideoRepository(Protocol):
    def save_videos(self, videos: list[Video]) -> None: ...

    def get_video(self, video_id: str) -> Video | None: ...

    def list_videos(self, channel_id: str, limit: int | None = None) -> list[Video]: ...


class RunRepository(Protocol):
    def start_run(self, video_id: str, stage: str, fingerprint: str | None) -> int: ...

    def finish_run(
        self, run_id: int, status: str, records: int | None = None, error: str | None = None
    ) -> None: ...

    def latest_runs(self, video_ids: list[str] | None = None) -> list[StageRun]: ...
