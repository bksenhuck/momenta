from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from momenta.analysis.text_filters import default_navigation_patterns
from momenta.core.scoring import NormalizationMethod


class TimestampConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    # Mentions up to `window_seconds` apart fall into the same region...
    window_seconds: float = Field(default=30.0, gt=0)
    # ...but a region never exceeds this span (prevents endless chaining).
    max_region_span_seconds: float = Field(default=120.0, gt=0)
    # People usually mark the start of the excerpt; the moment extends after the mention.
    pre_roll_seconds: float = Field(default=5.0, ge=0)
    default_moment_seconds: float = Field(default=45.0, gt=0)
    # A comment with more distinct timestamps than this is treated as an "index"
    # (e.g. a chapter list); each mention weighs 1/n.
    index_comment_threshold: int = Field(default=4, ge=1)
    # The interval is anchored on the most cited timestamp: at most this much
    # before and after it (the region's other mentions still count in the score).
    anchor_before_seconds: float = Field(default=30.0, ge=0)
    anchor_after_seconds: float = Field(default=60.0, ge=0)
    # Navigation comments ("o programa começa aos 10:08") do not signal interest.
    navigation_patterns: list[str] = Field(default_factory=default_navigation_patterns)
    min_unique_authors: int = Field(default=1, ge=1)
    likes_weight: float = Field(default=0.5, ge=0)
    replies_weight: float = Field(default=0.25, ge=0)
    normalization: NormalizationMethod = NormalizationMethod.LOG_ROBUST
