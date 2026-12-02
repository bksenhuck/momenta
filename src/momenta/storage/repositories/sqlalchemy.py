"""SQLAlchemy implementation of the index and run-history repositories.

A single class implements several protocols for simplicity; callers depend only
on the individual protocols.
"""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import select

from momenta.core.interfaces.repositories import StageRun
from momenta.core.models import Channel, Video
from momenta.storage.database import Database
from momenta.storage.schema import ChannelRow, StageRunRow, VideoRow


def _utc(dt: datetime) -> datetime:
    """SQLite drops tzinfo; normalize to aware UTC on read."""
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def _now() -> datetime:
    return datetime.now(UTC)


class SqlRepository:
    def __init__(self, db: Database) -> None:
        self._db = db

    # ------------------------------------------------------------------ channels

    def save_channel(self, channel: Channel) -> None:
        with self._db.session() as s:
            s.merge(ChannelRow(**channel.model_dump(), fetched_at=_now()))

    def get_channel(self, channel_id: str) -> Channel | None:
        with self._db.session() as s:
            row = s.get(ChannelRow, channel_id)
            if row is None:
                return None
            return Channel(
                id=row.id,
                title=row.title,
                description=row.description,
                uploads_playlist_id=row.uploads_playlist_id,
                thumbnail_url=row.thumbnail_url,
            )

    # ------------------------------------------------------------------ videos

    def save_videos(self, videos: list[Video]) -> None:
        now = _now()
        with self._db.session() as s:
            for v in videos:
                s.merge(VideoRow(**v.model_dump(), fetched_at=now))

    @staticmethod
    def _video(row: VideoRow) -> Video:
        return Video(
            id=row.id,
            channel_id=row.channel_id,
            title=row.title,
            published_at=_utc(row.published_at),
            duration_seconds=row.duration_seconds,
            view_count=row.view_count,
            like_count=row.like_count,
            comment_count=row.comment_count,
            privacy_status=row.privacy_status,
        )

    def get_video(self, video_id: str) -> Video | None:
        with self._db.session() as s:
            row = s.get(VideoRow, video_id)
            return self._video(row) if row else None

    def list_videos(self, channel_id: str, limit: int | None = None) -> list[Video]:
        with self._db.session() as s:
            q = (
                select(VideoRow)
                .where(VideoRow.channel_id == channel_id)
                .order_by(VideoRow.published_at.desc())
            )
            if limit:
                q = q.limit(limit)
            return [self._video(r) for r in s.scalars(q)]

    # ------------------------------------------------------------------ runs

    def start_run(self, video_id: str, stage: str, fingerprint: str | None) -> int:
        with self._db.session() as s:
            row = StageRunRow(
                video_id=video_id,
                stage=stage,
                status="running",
                fingerprint=fingerprint,
                started_at=_now(),
            )
            s.add(row)
            s.flush()
            return row.id

    def finish_run(
        self, run_id: int, status: str, records: int | None = None, error: str | None = None
    ) -> None:
        with self._db.session() as s:
            row = s.get(StageRunRow, run_id)
            if row is None:
                return
            now = _now()
            row.status = status
            row.finished_at = now
            row.duration_s = round((now - _utc(row.started_at)).total_seconds(), 3)
            row.records = records
            row.error = error[:2000] if error else None

    def latest_runs(self, video_ids: list[str] | None = None) -> list[StageRun]:
        """Most recent run per (video, stage)."""
        with self._db.session() as s:
            q = select(StageRunRow).order_by(StageRunRow.id.desc())
            if video_ids:
                q = q.where(StageRunRow.video_id.in_(video_ids))
            seen: set[tuple[str, str]] = set()
            out: list[StageRun] = []
            for r in s.scalars(q):
                key = (r.video_id, r.stage)
                if key in seen:
                    continue
                seen.add(key)
                out.append(
                    StageRun(
                        id=r.id,
                        video_id=r.video_id,
                        stage=r.stage,
                        status=r.status,
                        fingerprint=r.fingerprint,
                        started_at=_utc(r.started_at),
                        finished_at=_utc(r.finished_at) if r.finished_at else None,
                        duration_s=r.duration_s,
                        records=r.records,
                        error=r.error,
                    )
                )
            return out
