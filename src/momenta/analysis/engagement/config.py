from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from momenta.core.scoring import NormalizationMethod


class EngagementConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    min_comments: int = Field(default=1, ge=1)
    likes_weight: float = Field(default=1.0, ge=0)
    reply_authors_weight: float = Field(default=1.0, ge=0)
    participants_weight: float = Field(default=1.0, ge=0)
    # raw *= diversity_ratio ** diversity_exponent (0 = ignore concentration)
    diversity_exponent: float = Field(default=0.5, ge=0)
    normalization: NormalizationMethod = NormalizationMethod.LOG_ROBUST
