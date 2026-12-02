"""The 'Most Replayed' signal (relative intensity along the video)."""

from __future__ import annotations

from pydantic import Field

from momenta.core.models.base import DomainModel


class HeatmapPoint(DomainModel):
    start: float = Field(ge=0)
    end: float = Field(ge=0)
    intensity: float = Field(ge=0, le=1)  # relative: 1.0 = most replayed excerpt


class ReplayHeatmap(DomainModel):
    video_id: str
    source: str  # ex.: "yt-dlp"
    points: tuple[HeatmapPoint, ...]
