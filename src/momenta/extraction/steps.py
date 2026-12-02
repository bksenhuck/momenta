"""Steps of a video extraction. Each step produces a result saved to
``data/videos/<video_id>/<step>.json`` (see :mod:`momenta.extraction.store`).

Two kinds:

* **external** (``external = True``): data from YouTube or derived from an
  external source (metadata, comments, transcript, Most Replayed). Fetched
  **once**; the source is contacted again only with ``--refresh``
  (transcript: ``transcribe --force``).
* **derived**: analyses computed from other steps' files. Recomputed only when
  the *fingerprint* (version + parameters + inputs) changes or with ``--force``.

Order and dependencies::

    metadata -+- comments ---+- timestamps -+
              +- transcript -+- semantic ---+- engagement -+
              +- heatmap ------ replay ---------------------+- moments
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from pydantic import BaseModel

from momenta.aggregation.consolidation import TopicSimilarity
from momenta.aggregation.ranker import MomentRanker
from momenta.analysis.engagement.analyzer import EngagementAnalyzer
from momenta.analysis.replay.analyzer import ReplayAnalyzer
from momenta.analysis.semantic.analyzer import VERSION as SEMANTIC_VERSION
from momenta.analysis.semantic.analyzer import SemanticAnalyzer
from momenta.analysis.timestamps.analyzer import TimestampAnalyzer
from momenta.core.exceptions import QuotaExceededError
from momenta.core.models import (
    AnalysisResult,
    CandidateMoment,
    CommentCollection,
    Criterion,
    CriterionResult,
    CriterionStatus,
    CriterionSummary,
    DomainModel,
    ReplayHeatmap,
    Transcript,
    Video,
)
from momenta.infrastructure.settings import fingerprint

if TYPE_CHECKING:
    from momenta.extraction.store import StoredStep
    from momenta.pipeline.context import PipelineContext

MOMENTS_VERSION = "moments-1.3"  # 1.3: index comments are never titles


class HeatmapRecord(DomainModel):
    """Saved Most Replayed curve; ``heatmap=None`` records that the video has none."""

    heatmap: ReplayHeatmap | None = None


class SkipStep(Exception):  # noqa: N818 - control-flow signal, not an error
    """The step does not apply (e.g. Most Replayed disabled). Nothing is saved."""

    def __init__(self, reason: str, *, warn: bool = True) -> None:
        super().__init__(reason)
        self.reason = reason
        self.warn = warn  # add ``reason`` to the video's warnings


@dataclass
class ExtractionState:
    """Results available so far while extracting one video."""

    video: Video
    outputs: dict[str, Any] = field(default_factory=dict)
    fingerprints: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def get(self, step: str) -> Any:
        return self.outputs.get(step)


class Step(ABC):
    name: ClassVar[str]
    model: ClassVar[type[BaseModel]]
    external: ClassVar[bool] = False
    requires: ClassVar[tuple[str, ...]] = ()

    def __init__(self, ctx: PipelineContext) -> None:
        self.ctx = ctx

    # --- cache ---------------------------------------------------------------

    @abstractmethod
    def version(self) -> str: ...

    def fingerprint(self, state: ExtractionState) -> str:
        """Derived steps: hash of version + parameters + inputs."""
        return fingerprint(self.version(), [state.fingerprints.get(r) for r in self.requires])

    def refresh(self) -> bool:
        """External steps: fetch again even though a saved file exists?"""
        return self.ctx.options.refresh_comments

    def is_stale(self, info: StoredStep) -> bool:
        return False

    def output_fingerprint(self, result: BaseModel | None) -> str:
        """Fingerprint of this step's output, used as input by dependent steps."""
        if result is None:
            return "none"
        return fingerprint(result.model_dump(mode="json"))

    # --- execution -----------------------------------------------------------

    @abstractmethod
    def compute(self, state: ExtractionState) -> BaseModel: ...

    def should_save(self, result: BaseModel) -> bool:
        return True

    def count(self, result: BaseModel) -> int | None:
        return None

    def on_result(self, state: ExtractionState, result: BaseModel) -> None:  # noqa: B027
        """Hook for warnings derived from a (saved or new) result."""

    def on_missing(self, state: ExtractionState) -> None:  # noqa: B027
        """Hook called when the step produced no result (skipped/unavailable/failed)."""


# ============================================================================ external


class MetadataStep(Step):
    name = "metadata"
    model = Video
    external = True

    def version(self) -> str:
        return "youtube-data-api-v3"

    def compute(self, state: ExtractionState) -> BaseModel:
        # metadata comes from channel discovery / ``videos.list`` (a single call
        # made by Pipeline.resolve_videos); this step only saves it
        return state.video

    def on_result(self, state: ExtractionState, result: BaseModel) -> None:
        assert isinstance(result, Video)
        state.video = result


class CommentsStep(Step):
    name = "comments"
    model = CommentCollection
    external = True
    requires = ("metadata",)

    def __init__(self, ctx: PipelineContext) -> None:
        super().__init__(ctx)
        self.quota_exhausted = False

    def version(self) -> str:
        return "youtube-data-api-v3"

    def is_stale(self, info: StoredStep) -> bool:
        hours = self.ctx.config.collection.refresh_after_hours
        return hours is not None and datetime.now(UTC) - info.saved_at > timedelta(hours=hours)

    def compute(self, state: ExtractionState) -> BaseModel:
        if self.quota_exhausted:
            raise SkipStep("API quota exhausted in this run")
        try:
            return self.ctx.gateway.get_comments(
                state.video, self.ctx.config.collection.max_comments_per_video
            )
        except QuotaExceededError:
            self.quota_exhausted = True
            raise

    def count(self, result: BaseModel) -> int | None:
        assert isinstance(result, CommentCollection)
        return len(result.comments) + sum(len(c.replies) for c in result.comments)

    def output_fingerprint(self, result: BaseModel | None) -> str:
        if not isinstance(result, CommentCollection):
            return "none"
        return fingerprint(
            [(x.id, x.like_count, x.reply_count, len(x.replies)) for x in result.comments],
            result.comments_disabled,
        )

    def on_result(self, state: ExtractionState, result: BaseModel) -> None:
        assert isinstance(result, CommentCollection)
        if result.comments_disabled:
            state.warnings.append("comments are disabled on this video")
        elif result.truncated:
            state.warnings.append(
                f"collection limited to {len(result.comments)} threads "
                f"(of {result.reported_total or '?'} reported comments)"
            )

    def on_missing(self, state: ExtractionState) -> None:
        state.warnings.append("comments unavailable: comment-based criteria are compromised")


class TranscriptStep(Step):
    name = "transcript"
    model = Transcript
    external = True
    requires = ("metadata",)

    def version(self) -> str:
        return "transcription"

    def refresh(self) -> bool:
        return self.ctx.options.retranscribe

    def compute(self, state: ExtractionState) -> BaseModel:
        if self.ctx.options.skip_transcription:
            raise SkipStep("transcription skipped (--skip-transcription)")
        outcome = self.ctx.transcription.transcribe(state.video)
        if outcome.transcript is None:
            raise SkipStep(
                "transcript unavailable ("
                + ("; ".join(outcome.attempts) or "no provider configured")
                + ")"
            )
        return outcome.transcript

    def count(self, result: BaseModel) -> int | None:
        assert isinstance(result, Transcript)
        return len(result.segments)

    def output_fingerprint(self, result: BaseModel | None) -> str:
        return result.content_hash() if isinstance(result, Transcript) else "none"

    def on_missing(self, state: ExtractionState) -> None:
        state.warnings.append(
            "no transcript: semantic analysis unavailable; moments have no spoken "
            "excerpt and are not aligned to segments"
        )


class HeatmapStep(Step):
    name = "heatmap"
    model = HeatmapRecord
    external = True
    requires = ("metadata",)

    def version(self) -> str:
        return self.ctx.replay_provider.name

    def is_stale(self, info: StoredStep) -> bool:
        """A saved "no curve" answer expires: the curve appears once the video has views."""
        hours = self.ctx.config.replay.retry_missing_after_hours
        if hours is None or info.fingerprint != self.output_fingerprint(HeatmapRecord()):
            return False
        return datetime.now(UTC) - info.saved_at > timedelta(hours=hours)

    def compute(self, state: ExtractionState) -> BaseModel:
        if not self.ctx.replay_enabled:
            raise SkipStep("Most Replayed disabled (opt-in)", warn=False)
        return HeatmapRecord(heatmap=self.ctx.replay_provider.fetch_heatmap(state.video))

    def count(self, result: BaseModel) -> int | None:
        assert isinstance(result, HeatmapRecord)
        return len(result.heatmap.points) if result.heatmap else 0


# ============================================================================ derived


class CriterionStep(Step):
    model = CriterionResult
    criterion: ClassVar[Criterion]

    def should_save(self, result: BaseModel) -> bool:
        # failures are not cached: the next run tries again
        return isinstance(result, CriterionResult) and result.status is not CriterionStatus.FAILED

    def count(self, result: BaseModel) -> int | None:
        assert isinstance(result, CriterionResult)
        return len(result.candidates)

    def failed(self, video_id: str, error: Exception) -> CriterionResult:
        return CriterionResult.not_ok(
            video_id, self.criterion, CriterionStatus.FAILED, self.version(), str(error)[:300]
        )


class TimestampsStep(CriterionStep):
    name = "timestamps"
    criterion = Criterion.TIMESTAMPS
    requires = ("metadata", "comments")

    def __init__(self, ctx: PipelineContext) -> None:
        super().__init__(ctx)
        self.analyzer = TimestampAnalyzer(ctx.config.timestamps)

    def version(self) -> str:
        return self.analyzer.version

    def fingerprint(self, state: ExtractionState) -> str:
        return fingerprint(
            self.version(),
            self.analyzer.config,
            state.video.duration_seconds,
            state.fingerprints.get("comments"),
        )

    def compute(self, state: ExtractionState) -> BaseModel:
        return self.analyzer.analyze(state.video, state.get("comments"))


class SemanticStep(CriterionStep):
    name = "semantic"
    criterion = Criterion.SEMANTIC
    requires = ("comments", "transcript")

    def version(self) -> str:
        return SEMANTIC_VERSION

    def fingerprint(self, state: ExtractionState) -> str:
        cfg = self.ctx.config.semantic
        embedder = cfg.model if cfg.embedder == "sentence-transformers" else cfg.embedder
        if self.ctx.embedder_override is not None:
            embedder = self.ctx.embedder_override.name
        return fingerprint(
            self.version(),
            cfg,
            embedder,
            state.fingerprints.get("comments"),
            state.fingerprints.get("transcript"),
        )

    def compute(self, state: ExtractionState) -> BaseModel:
        # the embedding model is only loaded here (cache miss)
        analyzer = SemanticAnalyzer(self.ctx.config.semantic, self.ctx.embedder)
        return analyzer.analyze(state.video, state.get("comments"), state.get("transcript"))


class EngagementStep(CriterionStep):
    name = "engagement"
    criterion = Criterion.ENGAGEMENT
    requires = ("comments", "timestamps", "semantic")

    def __init__(self, ctx: PipelineContext) -> None:
        super().__init__(ctx)
        self.analyzer = EngagementAnalyzer(ctx.config.engagement)

    def version(self) -> str:
        return self.analyzer.version

    @staticmethod
    def _anchors(state: ExtractionState) -> list[CandidateMoment]:
        return [
            c
            for name in ("timestamps", "semantic")
            if isinstance(r := state.get(name), CriterionResult) and r.available
            for c in r.candidates
        ]

    def fingerprint(self, state: ExtractionState) -> str:
        return fingerprint(
            self.version(),
            self.analyzer.config,
            state.fingerprints.get("comments"),
            [
                (c.criterion, c.interval.start, c.interval.end, c.comment_ids)
                for c in self._anchors(state)
            ],
        )

    def compute(self, state: ExtractionState) -> BaseModel:
        return self.analyzer.analyze(state.video, state.get("comments"), self._anchors(state))


class ReplayStep(CriterionStep):
    name = "replay"
    criterion = Criterion.REPLAY
    requires = ("heatmap",)

    def __init__(self, ctx: PipelineContext) -> None:
        super().__init__(ctx)
        cfg = ctx.config.replay.model_copy(update={"enabled": ctx.replay_enabled})
        self.analyzer = ReplayAnalyzer(cfg)

    def version(self) -> str:
        return self.analyzer.version

    def fingerprint(self, state: ExtractionState) -> str:
        return fingerprint(self.version(), self.analyzer.config, state.fingerprints.get("heatmap"))

    def compute(self, state: ExtractionState) -> BaseModel:
        record = state.get("heatmap")
        heatmap = record.heatmap if isinstance(record, HeatmapRecord) else None
        return self.analyzer.analyze(state.video, heatmap)


CRITERION_STEPS: dict[Criterion, str] = {
    Criterion.TIMESTAMPS: TimestampsStep.name,
    Criterion.SEMANTIC: SemanticStep.name,
    Criterion.ENGAGEMENT: EngagementStep.name,
    Criterion.REPLAY: ReplayStep.name,
}


class MomentsStep(Step):
    """Combines the four criteria into the video's ranking of moments."""

    name = "moments"
    model = AnalysisResult
    requires = ("metadata", "transcript", "timestamps", "semantic", "engagement", "replay")

    def __init__(self, ctx: PipelineContext) -> None:
        super().__init__(ctx)
        self.ranker = MomentRanker(ctx.config.aggregation)

    def version(self) -> str:
        return MOMENTS_VERSION

    def _use_topic(self, state: ExtractionState) -> bool:
        cfg = self.ctx.config
        return (
            cfg.aggregation.topic_split_similarity is not None
            and state.get("transcript") is not None
            and cfg.semantic.enabled
        )

    @staticmethod
    def _results(state: ExtractionState) -> list[CriterionResult]:
        results = (state.get(name) for name in CRITERION_STEPS.values())
        return [r for r in results if isinstance(r, CriterionResult)]

    def fingerprint(self, state: ExtractionState) -> str:
        cfg = self.ctx.config
        use_topic = self._use_topic(state)
        return fingerprint(
            self.version(),
            cfg.aggregation,
            state.fingerprints.get("metadata"),
            [
                r.model_dump(mode="json", include={"criterion", "status", "candidates"})
                for r in self._results(state)
            ],
            state.fingerprints.get("transcript"),
            use_topic,
            cfg.semantic.model if use_topic else None,
            sorted(state.warnings),
        )

    def _topic_similarity(self) -> TopicSimilarity:
        embedder = self.ctx.embedder

        def sim(a: str, b: str) -> float:
            v = embedder.embed([a, b], role="passage")
            return float(np.dot(v[0], v[1]))

        return sim

    def compute(self, state: ExtractionState) -> BaseModel:
        results = self._results(state)
        transcript = state.get("transcript")
        record = state.get("heatmap")
        moments = self.ranker.rank(
            state.video,
            results,
            transcript,
            state.get("comments"),
            self._topic_similarity() if self._use_topic(state) else None,
        )
        return AnalysisResult(
            video=state.video,
            generated_at=datetime.now(UTC),
            moments=tuple(moments),
            criteria={
                r.criterion: CriterionSummary(
                    criterion=r.criterion,
                    status=r.status,
                    algorithm_version=r.algorithm_version,
                    candidate_count=len(r.candidates),
                    reason=r.reason,
                    diagnostics=r.diagnostics,
                )
                for r in results
            },
            weights=dict(self.ctx.config.aggregation.weights),
            transcript_available=transcript is not None,
            transcript_source=transcript.source if transcript else None,
            warnings=tuple(state.warnings),
            heatmap=record.heatmap if isinstance(record, HeatmapRecord) else None,
            fingerprint=self.fingerprint(state),
        )

    def count(self, result: BaseModel) -> int | None:
        assert isinstance(result, AnalysisResult)
        return len(result.moments)


STEP_TYPES: tuple[Callable[[PipelineContext], Step], ...] = (
    MetadataStep,
    CommentsStep,
    TranscriptStep,
    HeatmapStep,
    TimestampsStep,
    SemanticStep,
    EngagementStep,
    ReplayStep,
    MomentsStep,
)
STEP_NAMES: tuple[str, ...] = (
    "metadata",
    "comments",
    "transcript",
    "heatmap",
    "timestamps",
    "semantic",
    "engagement",
    "replay",
    "moments",
)
