"""Common base of the domain models.

All models are immutable (``frozen``) and reject unknown fields.
Collections are exposed as ``tuple`` so no module can mutate shared
structures by mistake.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, model_validator


class DomainModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class TimeInterval(DomainModel):
    """Closed time interval ``[start, end]`` in seconds."""

    start: float
    end: float

    @model_validator(mode="after")
    def _check_order(self) -> TimeInterval:
        if self.start < 0:
            raise ValueError(f"start cannot be negative: {self.start}")
        if self.end < self.start:
            raise ValueError(f"end ({self.end}) < start ({self.start})")
        return self

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def midpoint(self) -> float:
        return (self.start + self.end) / 2

    def gap_to(self, other: TimeInterval) -> float:
        """Distance between the intervals (0 when they overlap)."""
        if self.end < other.start:
            return other.start - self.end
        if other.end < self.start:
            return self.start - other.end
        return 0.0

    def overlap(self, other: TimeInterval) -> float:
        return max(0.0, min(self.end, other.end) - max(self.start, other.start))

    def union(self, other: TimeInterval) -> TimeInterval:
        return TimeInterval(start=min(self.start, other.start), end=max(self.end, other.end))

    def clip(self, max_end: float) -> TimeInterval:
        end = min(self.end, max_end)
        return TimeInterval(start=min(self.start, end), end=end)
