from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class MatchingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    window_seconds: float = Field(default=45.0, gt=0)
    stride_seconds: float = Field(default=15.0, gt=0)
    # Below this there is no match (result "no match").
    min_similarity: float = Field(default=0.45, ge=-1, le=1)
    # Minimum gap to the best non-adjacent excerpt (generic topics have a low margin).
    min_margin: float = Field(default=0.05, ge=0)
    # Values at which each confidence component saturates at 1.
    similarity_full: float = Field(default=0.75, gt=0, le=1)
    margin_full: float = Field(default=0.2, gt=0)
    # A member "supports" the match if its best excerpt is within X s of the chosen one.
    support_tolerance_seconds: float = Field(default=90.0, ge=0)
    # Expand the interval to neighboring windows that are almost as similar (ongoing discussion).
    expand_delta: float = Field(default=0.03, ge=0)
    max_match_seconds: float = Field(default=180.0, gt=0)
