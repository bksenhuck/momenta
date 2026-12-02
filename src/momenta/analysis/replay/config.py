from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class ReplayConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Unofficial source (public page data via yt-dlp). Opt-in - see ADR 0004.
    enabled: bool = False
    # YouTube only shows Most Replayed once a video has enough views (often days after
    # publishing). A saved "no curve" answer is fetched again after this many hours
    # (None = never). Saved curves are kept until `--refresh`.
    retry_missing_after_hours: float | None = Field(default=24.0, gt=0)
    # The start of a video concentrates plays for trivial reasons.
    ignore_first_seconds: float = Field(default=30.0, ge=0)
    min_intensity: float = Field(default=0.4, ge=0, le=1)
    peak_quantile: float = Field(default=0.85, ge=0, le=1)
    merge_gap_bins: int = Field(default=1, ge=0)
    max_regions: int = Field(default=10, ge=1)
    # Bin width at which localization is considered precise (confidence = 1).
    precise_bin_seconds: float = Field(default=30.0, gt=0)
