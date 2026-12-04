from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator

from momenta.core.models import Criterion
from momenta.core.scoring import validate_weights


def _default_weights() -> dict[Criterion, float]:
    return {
        Criterion.TIMESTAMPS: 0.35,
        Criterion.SEMANTIC: 0.25,
        Criterion.ENGAGEMENT: 0.20,
        Criterion.REPLAY: 0.20,
    }


class AggregationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Initial hypotheses, not statistical truths - recalibrate with `momenta evaluate`.
    weights: dict[Criterion, float] = Field(default_factory=_default_weights)
    merge_gap_seconds: float = Field(default=15.0, ge=0)
    # Overlap (share of the shorter candidate) from which it is the same moment.
    overlap_merge_ratio: float = Field(default=0.5, gt=0, le=1)
    min_moment_seconds: float = Field(default=30.0, gt=0)
    max_moment_seconds: float = Field(default=240.0, gt=0)
    # Do not merge neighbors whose transcript excerpts are less similar than this.
    topic_split_similarity: float | None = Field(default=0.25, ge=-1, le=1)
    snap_to_transcript: bool = True
    # Extra seconds added before the start and after the end of every final moment.
    edge_padding_seconds: float = Field(default=1.0, ge=0)
    top_k: int = Field(default=10, ge=1)
    min_final_score: float = Field(default=0.0, ge=0, le=1)

    @field_validator("weights")
    @classmethod
    def _weights(cls, v: dict[Criterion, float]) -> dict[Criterion, float]:
        validate_weights(v)  # validates; renormalization happens per video
        return v
