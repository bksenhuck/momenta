"""Momenta domain models (contracts between modules)."""

from momenta.core.models.base import DomainModel, TimeInterval
from momenta.core.models.evidence import (
    CandidateMoment,
    Criterion,
    CriterionResult,
    CriterionStatus,
    EngagementEvidence,
    Evidence,
    ReplayEvidence,
    SegmentMatch,
    SemanticCluster,
    TimestampEvidence,
    TimestampMention,
)
from momenta.core.models.moments import AnalysisResult, CriterionSummary, FinalMoment
from momenta.core.models.replay import HeatmapPoint, ReplayHeatmap
from momenta.core.models.transcript import Transcript, TranscriptSegment
from momenta.core.models.youtube import (
    Channel,
    Comment,
    CommentCollection,
    CommentReply,
    Playlist,
    Video,
)

__all__ = [
    "AnalysisResult",
    "CandidateMoment",
    "Channel",
    "Comment",
    "CommentCollection",
    "CommentReply",
    "Criterion",
    "CriterionResult",
    "CriterionStatus",
    "CriterionSummary",
    "DomainModel",
    "EngagementEvidence",
    "Evidence",
    "FinalMoment",
    "HeatmapPoint",
    "Playlist",
    "ReplayEvidence",
    "ReplayHeatmap",
    "SegmentMatch",
    "SemanticCluster",
    "TimeInterval",
    "TimestampEvidence",
    "TimestampMention",
    "Transcript",
    "TranscriptSegment",
    "Video",
]
