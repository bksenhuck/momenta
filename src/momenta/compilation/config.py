from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator


def _default_checkpoints() -> list[int]:
    return [5, 10, 15, 20, 30, 45, 60]


class CompilationConfig(BaseModel):
    """Cross-episode ranking parameters (see docs/scoring.md, section 6)."""

    model_config = ConfigDict(extra="forbid")

    # Duration budget of the compilation (None = no cut line, everything is listed).
    target_minutes: float | None = Field(default=20.0, gt=0)
    # A moment is a *replay highlight* when its share of the episode's replays is at
    # least `highlight_min_concentration` times its share of the episode's time ...
    highlight_min_concentration: float = Field(default=3.0, ge=1)
    # ... and it holds at least this share of the episode's replays.
    highlight_min_share: float = Field(default=0.05, ge=0, le=1)
    # Global score = episode_weight * in-episode score + (1 - episode_weight) * audience.
    episode_weight: float = Field(default=0.4, ge=0, le=1)
    # Audience = weighted mean of the (log-scaled, absolute) replay and comment signals.
    replay_weight: float = Field(default=0.7, ge=0)
    comments_weight: float = Field(default=0.3, ge=0)
    # Cap per episode (None = no cap), so one episode cannot fill the whole compilation.
    max_moments_per_video: int | None = Field(default=None, ge=1)
    # Budgets (minutes) shown in the "duration vs. coverage" table.
    checkpoints_minutes: list[int] = Field(default_factory=_default_checkpoints)

    @model_validator(mode="after")
    def _audience_weights(self) -> CompilationConfig:
        if self.replay_weight + self.comments_weight <= 0:
            raise ValueError("replay_weight + comments_weight must be positive")
        return self
