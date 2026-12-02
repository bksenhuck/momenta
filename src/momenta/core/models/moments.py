"""Consolidated moments and the final result of an episode's analysis."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import Field

from momenta.core.models.base import DomainModel, TimeInterval
from momenta.core.models.evidence import CandidateMoment, Criterion, CriterionStatus
from momenta.core.models.replay import ReplayHeatmap
from momenta.core.models.youtube import Video


class CriterionSummary(DomainModel):
    criterion: Criterion
    status: CriterionStatus
    algorithm_version: str
    candidate_count: int
    reason: str | None = None
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class FinalMoment(DomainModel):
    rank: int = Field(ge=1)
    video_id: str
    interval: TimeInterval
    title: str
    url: str
    final_score: float = Field(ge=0, le=1)
    # None => criterion unavailable for the video (left out of the computation)
    # 0.0  => criterion available, but it did not identify this moment
    criterion_scores: dict[Criterion, float | None]
    effective_weights: dict[Criterion, float]
    criteria_present: tuple[Criterion, ...]
    transcript_excerpt: str | None = None
    comment_count: int = 0
    unique_authors: int = 0
    total_likes: int = 0
    total_replies: int = 0
    replay_intensity: float | None = None
    semantic_confidence: float | None = None
    justification: str
    sources: tuple[CandidateMoment, ...]


class AnalysisResult(DomainModel):
    video: Video
    generated_at: datetime
    moments: tuple[FinalMoment, ...]
    criteria: dict[Criterion, CriterionSummary]
    weights: dict[Criterion, float]
    transcript_available: bool
    transcript_source: str | None = None
    warnings: tuple[str, ...] = ()
    heatmap: ReplayHeatmap | None = None
    fingerprint: str
