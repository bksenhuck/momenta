"""Output contract of the analyzers.

The four criteria produce a ``CriterionResult`` containing ``CandidateMoment``s.
Aggregation consumes only these types: it knows nothing about each analyzer's
internals. The criterion-specific evidence is carried in
``CandidateMoment.evidence`` (a union discriminated by ``kind``) only for
explainability and reports.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import Field

from momenta.core.models.base import DomainModel, TimeInterval


class Criterion(StrEnum):
    TIMESTAMPS = "timestamps"
    SEMANTIC = "semantic"
    ENGAGEMENT = "engagement"
    REPLAY = "replay"


class CriterionStatus(StrEnum):
    OK = "ok"  # ran; may have zero candidates
    UNAVAILABLE = "unavailable"  # required data missing (e.g. no transcript)
    DISABLED = "disabled"  # turned off by configuration/CLI
    FAILED = "failed"  # error during execution


# --------------------------------------------------------------------------- evidence


class TimestampMention(DomainModel):
    comment_id: str
    author_id: str
    seconds: int = Field(ge=0)
    raw: str
    is_reply: bool = False
    weight: float = Field(gt=0, le=1, default=1.0)  # < 1 for index comments


class TimestampEvidence(DomainModel):
    kind: Literal["timestamps"] = "timestamps"
    mentions: tuple[TimestampMention, ...]
    mention_count: int
    comment_count: int
    unique_authors: int
    weighted_authors: float
    likes_dedup: int  # sum, per author, of the likes of their most-liked comment
    total_replies: int
    peak_second: int


class SegmentMatch(DomainModel):
    interval: TimeInterval
    similarity: float
    margin: float  # gap to the second best (non-adjacent) excerpt
    confidence: float = Field(ge=0, le=1)
    transcript_excerpt: str


class SemanticCluster(DomainModel):
    kind: Literal["semantic"] = "semantic"
    cluster_id: int
    label: str
    keywords: tuple[str, ...]
    representative_comments: tuple[str, ...]
    comment_ids: tuple[str, ...]
    size: int
    unique_authors: int
    best_similarity: float
    match: SegmentMatch | None = None


class EngagementEvidence(DomainModel):
    kind: Literal["engagement"] = "engagement"
    source_criterion: Criterion
    comment_count: int
    unique_authors: int
    effective_authors: float  # inverse Simpson index over per-author participation
    diversity_ratio: float = Field(ge=0, le=1)
    total_likes: int
    likes_dedup: int
    reply_count: int
    unique_reply_authors: int


class ReplayEvidence(DomainModel):
    kind: Literal["replay"] = "replay"
    peak_intensity: float = Field(ge=0, le=1)
    mean_intensity: float = Field(ge=0, le=1)
    peak_second: float
    baseline: float  # median intensity of the video


Evidence = Annotated[
    TimestampEvidence | SemanticCluster | EngagementEvidence | ReplayEvidence,
    Field(discriminator="kind"),
]


# --------------------------------------------------------------------------- contratos


class CandidateMoment(DomainModel):
    video_id: str
    criterion: Criterion
    interval: TimeInterval
    raw_score: float = Field(ge=0)
    score: float = Field(ge=0, le=1)  # normalized within the video/criterion
    confidence: float = Field(ge=0, le=1)
    evidence_count: int = Field(ge=0)
    comment_ids: tuple[str, ...] = ()
    justification: str
    algorithm_version: str
    evidence: Evidence


class CriterionResult(DomainModel):
    video_id: str
    criterion: Criterion
    status: CriterionStatus
    algorithm_version: str
    candidates: tuple[CandidateMoment, ...] = ()
    reason: str | None = None  # reason for UNAVAILABLE/DISABLED/FAILED
    diagnostics: dict[str, Any] = Field(default_factory=dict)

    @property
    def available(self) -> bool:
        return self.status is CriterionStatus.OK

    @classmethod
    def not_ok(
        cls,
        video_id: str,
        criterion: Criterion,
        status: CriterionStatus,
        version: str,
        reason: str,
    ) -> CriterionResult:
        return cls(
            video_id=video_id,
            criterion=criterion,
            status=status,
            algorithm_version=version,
            reason=reason,
        )
