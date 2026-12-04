"""Cross-episode compilation results (serialized to ``report.json``)."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import Field

from momenta.core.models import DomainModel, ReplayHeatmap, TimeInterval


class Tier(StrEnum):
    HIGHLIGHT = "highlight"  # the audience clearly came back to this excerpt
    FILL = "fill"  # ranked by the global score after the highlights


class CompiledMoment(DomainModel):
    position: int = Field(ge=1)  # order in the compilation (highlights first)
    tier: Tier
    selected: bool  # fits within the duration budget
    cumulative_seconds: float  # compilation length up to this moment (selected ones only)
    video_id: str
    video_title: str
    episode_rank: int = Field(ge=1)
    interval: TimeInterval
    url: str
    title: str
    duration_seconds: float
    episode_score: float = Field(ge=0, le=1)
    # Replay metrics (None when the episode has no Most Replayed curve)
    replay_share: float | None = None  # share of the episode's replays in the interval
    time_share: float | None = None  # share of the episode's duration
    concentration: float | None = None  # replay_share / time_share
    estimated_replay_views: float | None = None  # views x replay_share (an estimate)
    # Comment signals (absolute)
    unique_authors: int = 0
    total_likes: int = 0
    total_replies: int = 0
    replay_signal: float | None = Field(default=None, ge=0, le=1)  # log-scaled, across set
    comment_signal: float = Field(default=0.0, ge=0, le=1)  # log-scaled, across set
    global_score: float = Field(ge=0, le=1)
    transcript_excerpt: str | None = None
    justification: str = ""


class ChannelSummary(DomainModel):
    id: str
    title: str
    url: str
    thumbnail_url: str  # channel avatar; empty when unknown
    episodes: int


class EpisodeSummary(DomainModel):
    video_id: str
    title: str
    url: str
    channel_id: str
    channel_title: str
    thumbnail_url: str  # public thumbnail CDN (i.ytimg.com), loaded by the browser
    published_at: datetime
    duration_seconds: int
    view_count: int | None
    has_heatmap: bool
    moments: int
    highlights: int
    selected: int
    selected_seconds: float
    max_concentration: float | None = None
    top_replay_share: float | None = None
    covered_replay_share: float | None = None  # replay share of the episode that was selected
    heatmap: ReplayHeatmap | None = None


class CoveragePoint(DomainModel):
    """What a compilation of ``minutes`` would contain (same ordering, greedy fill)."""

    minutes: float
    moments: int
    episodes: int
    seconds: float
    # Share of all estimated replays (across episodes with a curve) inside the compilation.
    replay_coverage: float | None = None
    # Share of the ranking held by the compilation, over all candidate moments. The
    # global score of a moment = episode part + replay part + comments part, so each
    # column is "sum of that part in the compilation / sum over every candidate", and
    # ranking_coverage is the same for the whole score (a mix of the three).
    episode_score_coverage: float | None = None
    replay_score_coverage: float | None = None  # None when no episode has a curve
    comment_score_coverage: float | None = None
    ranking_coverage: float | None = None


class Compilation(DomainModel):
    generated_at: datetime
    name: str
    target_seconds: float | None
    total_seconds: float  # all candidate moments together
    selected_seconds: float
    replay_coverage: float | None  # of the selected moments
    ranking_coverage: float | None = None  # share of the total global score selected
    moments: tuple[CompiledMoment, ...]
    channels: tuple[ChannelSummary, ...] = ()
    episodes: tuple[EpisodeSummary, ...]
    coverage: tuple[CoveragePoint, ...]
    parameters: dict[str, object]
