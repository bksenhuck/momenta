"""Orchestration over several videos: selection (channel / ids), extraction and reading.

Each video is extracted by :class:`momenta.extraction.VideoExtractor`, in
steps saved to ``data/videos/<id>/<step>.json``. SQLite holds only the
channel/video index and the run history.
"""

from __future__ import annotations

from momenta.core.models import (
    AnalysisResult,
    CommentCollection,
    Criterion,
    CriterionResult,
    Playlist,
    Transcript,
    Video,
)
from momenta.extraction import VideoExtractor, VideoReport
from momenta.extraction.steps import CRITERION_STEPS
from momenta.infrastructure.logging import get_logger, log_context
from momenta.pipeline.context import PipelineContext

log = get_logger(__name__)

STAGE_DISCOVER = "discover"

__all__ = ["Pipeline", "VideoReport"]


class Pipeline:
    def __init__(self, ctx: PipelineContext) -> None:
        self.ctx = ctx
        self.extractor = VideoExtractor(ctx)

    # ================================================================ video selection

    def discover_channel(self, channel_id: str, limit: int) -> list[Video]:
        """Most recent public episodes of the channel.

        Uses local storage once the channel has been discovered; YouTube is queried only
        the first time, when more episodes than ever fetched are requested, or with ``--refresh``.
        """
        repo = self.ctx.repo
        if not self.ctx.options.refresh_comments and repo.get_channel(channel_id):
            last = next(
                (r for r in repo.latest_runs([channel_id]) if r.stage == STAGE_DISCOVER), None
            )
            searched = int(last.fingerprint) if last and last.fingerprint else 0
            local = repo.list_videos(channel_id, limit)
            # we already fetched at least `limit` episodes: local storage is enough
            if len(local) >= limit or searched >= limit:
                log.info(
                    "episodes from local storage (use --refresh to fetch new ones)",
                    extra={"channel_id": channel_id, "videos": len(local)},
                )
                return local
        gw = self.ctx.gateway
        with log_context(stage="discover"):
            run = repo.start_run(channel_id, STAGE_DISCOVER, str(limit))
            channel = gw.get_channel(channel_id)
            repo.save_channel(channel)
            videos = gw.list_videos(channel, limit, self.ctx.config.collection.min_duration_seconds)
            repo.save_videos(videos)
            repo.finish_run(run, "done", len(videos))
            log.info(
                "episodes found",
                extra={"channel": channel.title, "videos": len(videos)},
            )
            return videos

    def discover_playlist(
        self, playlist_id: str, limit: int | None = None
    ) -> tuple[Playlist, list[Video]]:
        """Episodes of a playlist, in playlist order (always queried: playlists change)."""
        gw = self.ctx.gateway
        with log_context(stage="discover"):
            playlist = gw.get_playlist(playlist_id)
            videos = gw.list_playlist_videos(
                playlist_id, limit, self.ctx.config.collection.min_duration_seconds
            )
            self.ctx.repo.save_videos(videos)
            log.info(
                "playlist episodes found",
                extra={"playlist": playlist.title, "videos": len(videos)},
            )
            return playlist, videos

    def resolve_videos(
        self,
        channel_id: str | None,
        video_ids: list[str] | None,
        limit: int | None,
        *,
        fetch_missing: bool,
    ) -> list[Video]:
        repo = self.ctx.repo
        if video_ids:
            found = {v.id: v for vid in video_ids if (v := self.load_video(vid))}
            missing = [v for v in video_ids if v not in found]
            if missing and fetch_missing:
                fetched = self.ctx.gateway.get_videos(missing)
                repo.save_videos(fetched)
                found.update({v.id: v for v in fetched})
            for vid in video_ids:
                if vid not in found:
                    log.warning("video not found", extra={"video_id": vid})
            return [found[v] for v in video_ids if v in found]
        if channel_id:
            return repo.list_videos(channel_id, limit)
        return []

    def load_video(self, video_id: str) -> Video | None:
        return self.ctx.store.read(video_id, "metadata", Video) or self.ctx.repo.get_video(video_id)

    # ================================================================ extraction

    def analyze_video(
        self, video: Video, *, until: str | None = None, offline: bool = False
    ) -> tuple[AnalysisResult | None, VideoReport]:
        """Run the video's steps (see ``VideoExtractor.extract``)."""
        result, report, _ = self.extractor.extract(video, until=until, offline=offline)
        return result, report

    def run_until(self, video: Video, step: str, *, offline: bool = False) -> object:
        """Run up to ``step`` and return its result."""
        _, _, state = self.extractor.extract(video, until=step, offline=offline)
        result: object = state.get(step)
        return result

    # ================================================================ leitura

    def load_result(self, video_id: str) -> AnalysisResult | None:
        return self.ctx.store.read(video_id, "moments", AnalysisResult)

    def load_criterion(self, video_id: str, criterion: Criterion) -> CriterionResult | None:
        return self.ctx.store.read(video_id, CRITERION_STEPS[criterion], CriterionResult)

    def load_comments(self, video_id: str) -> CommentCollection | None:
        return self.ctx.store.read(video_id, "comments", CommentCollection)

    def load_transcript(self, video_id: str) -> Transcript | None:
        return self.ctx.store.read(video_id, "transcript", Transcript)
