"""Cross-episode ranking: the best moments among N analyzed episodes.

Each episode is ranked on its own (``moments`` step), so every episode's #1 has a
score close to 1.0 whether its replay curve has a huge spike or is almost flat.
Comparing episodes therefore needs signals that mean the same in every episode:

* **replay share** - area of the Most Replayed curve inside the moment divided by
  the area of the whole curve. The curve is normalized per video (peak = 1), so
  this is a share of the episode's replays, not a count.
* **concentration** - replay share / time share. ``4x`` = the moment holds four
  times more replays than its length alone would explain.
* **estimated replay views** - ``views x replay share``. Assumes the replay volume
  of an episode is proportional to its views; an estimate, not a count.
* **comment signal** - unique authors, likes and replies of the moment's comments,
  in absolute numbers.

Absolute signals are log-scaled (``log1p(x) / max log1p(x)`` over all moments of
the set), so one viral episode does not flatten every other one.

Ordering:

1. **Replay highlights** (concentration >= ``highlight_min_concentration`` and
   share >= ``highlight_min_share``), by estimated replay views.
2. **Fill**: every other moment, by the global score
   ``episode_weight x episode score + (1 - episode_weight) x audience``, where
   audience is the weighted mean of the replay and comment signals (renormalized
   when the episode has no replay curve).

Moments are then taken in that order while they fit in the duration budget
(greedy: a moment that does not fit is skipped and shorter ones may still fit).
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime

from momenta.compilation.config import CompilationConfig
from momenta.compilation.models import (
    ChannelSummary,
    Compilation,
    CompiledMoment,
    CoveragePoint,
    EpisodeSummary,
    Tier,
)
from momenta.core.models import AnalysisResult, Channel, FinalMoment, ReplayHeatmap, TimeInterval


def replay_share(heatmap: ReplayHeatmap | None, interval: TimeInterval) -> float | None:
    """Share of the curve's area that falls inside ``interval`` (None without a curve)."""
    if heatmap is None or not heatmap.points:
        return None
    total = sum(p.intensity * (p.end - p.start) for p in heatmap.points)
    if total <= 0:
        return None
    inside = sum(
        p.intensity * max(0.0, min(interval.end, p.end) - max(interval.start, p.start))
        for p in heatmap.points
    )
    return inside / total


def _log_scale(values: Sequence[float | None]) -> list[float | None]:
    """``log1p(x) / max(log1p(x))``; None stays None, an all-zero set maps to 0."""
    logged = [None if v is None else math.log1p(max(v, 0.0)) for v in values]
    ref = max((v for v in logged if v is not None), default=0.0)
    return [None if v is None else (v / ref if ref > 0 else 0.0) for v in logged]


def default_name(results: Sequence[AnalysisResult], now: datetime) -> str:
    ids = ",".join(sorted(r.video.id for r in results))
    digest = hashlib.sha1(ids.encode(), usedforsecurity=False).hexdigest()[:6]
    return f"{now:%Y-%m-%d}_{len(results)}-episodes_{digest}"


@dataclass
class _Draft:
    result: AnalysisResult
    moment: FinalMoment
    duration: float
    share: float | None
    time_share: float | None
    estimated: float | None
    replay_signal: float | None = None
    comment_signal: float = 0.0
    global_score: float = 0.0
    # Parts of the global score (they add up to it): episode, replay, comments.
    parts: tuple[float, float, float] = (0.0, 0.0, 0.0)
    tier: Tier = Tier.FILL

    @property
    def concentration(self) -> float | None:
        if self.share is None or not self.time_share:
            return None
        return self.share / self.time_share


@dataclass
class _Selection:
    selected: list[bool]
    cumulative: list[float]
    seconds: float = 0.0
    estimated: float = 0.0
    parts: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    per_video: Counter[str] = field(default_factory=Counter)


class CompilationBuilder:
    def __init__(self, config: CompilationConfig) -> None:
        self.cfg = config

    def build(
        self,
        results: Sequence[AnalysisResult],
        *,
        name: str | None = None,
        target_minutes: float | None = None,
        channels: Mapping[str, Channel] | None = None,
        now: datetime | None = None,
    ) -> Compilation:
        now = now or datetime.now(UTC)
        minutes = target_minutes if target_minutes is not None else self.cfg.target_minutes
        target = minutes * 60 if minutes is not None else None

        drafts = self._order(self._score([self._draft(r, m) for r in results for m in r.moments]))
        replay_total = self._replay_total(results)
        parts_total = self._parts_total(drafts)
        chosen = self._select(drafts, target)

        moments = tuple(
            self._compiled(i, d, chosen.selected[i], chosen.cumulative[i])
            for i, d in enumerate(drafts)
        )
        return Compilation(
            generated_at=now,
            name=name or default_name(results, now),
            target_seconds=target,
            total_seconds=sum(d.duration for d in drafts),
            selected_seconds=chosen.seconds,
            replay_coverage=chosen.estimated / replay_total if replay_total else None,
            ranking_coverage=self._ranking_coverage(chosen, parts_total)["ranking_coverage"],
            moments=moments,
            channels=tuple(self._channels(results, channels or {})),
            episodes=tuple(self._episodes(results, moments, channels or {})),
            coverage=tuple(self._coverage(drafts, replay_total, parts_total)),
            parameters=self.cfg.model_dump(mode="json") | {"target_minutes": minutes},
        )

    # ------------------------------------------------------------------ scoring

    @staticmethod
    def _draft(result: AnalysisResult, moment: FinalMoment) -> _Draft:
        iv = moment.interval
        duration = max(iv.end - iv.start, 0.0)
        share = replay_share(result.heatmap, iv)
        video_len = result.video.duration_seconds
        views = result.video.view_count
        return _Draft(
            result=result,
            moment=moment,
            duration=duration,
            share=share,
            time_share=duration / video_len if video_len > 0 else None,
            estimated=share * views if share is not None and views is not None else None,
        )

    def _score(self, drafts: list[_Draft]) -> list[_Draft]:
        cfg = self.cfg
        replay = _log_scale([d.estimated for d in drafts])
        components = [
            _log_scale([float(getattr(d.moment, attr)) for d in drafts])
            for attr in ("unique_authors", "total_likes", "total_replies")
        ]
        for i, d in enumerate(drafts):
            d.replay_signal = replay[i]
            d.comment_signal = sum(c[i] or 0.0 for c in components) / len(components)
            audience_weight = 1 - cfg.episode_weight
            if d.replay_signal is None:  # no curve: the comments take the whole audience part
                replay_part, comment_part = 0.0, audience_weight * d.comment_signal
            else:
                total_w = cfg.replay_weight + cfg.comments_weight
                replay_part = audience_weight * cfg.replay_weight / total_w * d.replay_signal
                comment_part = audience_weight * cfg.comments_weight / total_w * d.comment_signal
            d.parts = (cfg.episode_weight * d.moment.final_score, replay_part, comment_part)
            d.global_score = min(1.0, sum(d.parts))
            conc = d.concentration
            if (
                conc is not None
                and d.share is not None
                and conc >= cfg.highlight_min_concentration
                and d.share >= cfg.highlight_min_share
            ):
                d.tier = Tier.HIGHLIGHT
        return drafts

    @staticmethod
    def _order(drafts: list[_Draft]) -> list[_Draft]:
        highlights = sorted(
            (d for d in drafts if d.tier is Tier.HIGHLIGHT),
            key=lambda d: (d.estimated or 0.0, d.global_score),
            reverse=True,
        )
        fill = sorted(
            (d for d in drafts if d.tier is Tier.FILL),
            key=lambda d: (d.global_score, d.moment.final_score),
            reverse=True,
        )
        return highlights + fill

    # ------------------------------------------------------------------ selection

    def _select(self, drafts: list[_Draft], target: float | None) -> _Selection:
        cap = self.cfg.max_moments_per_video
        sel = _Selection(selected=[], cumulative=[])
        for d in drafts:
            vid = d.result.video.id
            fits = target is None or sel.seconds + d.duration <= target
            ok = fits and (cap is None or sel.per_video[vid] < cap)
            if ok:
                sel.seconds += d.duration
                sel.estimated += d.estimated or 0.0
                sel.parts = [a + b for a, b in zip(sel.parts, d.parts, strict=True)]
                sel.per_video[vid] += 1
            sel.selected.append(ok)
            sel.cumulative.append(sel.seconds)
        return sel

    @staticmethod
    def _replay_total(results: Sequence[AnalysisResult]) -> float:
        """Estimated replays of all episodes with a curve (= sum of their views)."""
        return float(
            sum(
                r.video.view_count or 0
                for r in results
                if r.heatmap is not None and r.heatmap.points
            )
        )

    @staticmethod
    def _parts_total(drafts: list[_Draft]) -> tuple[float, float, float] | None:
        """Sum of each global-score part over every candidate moment (None for 0 drafts).

        A part that sums to 0 (e.g. replay when no episode has a curve) is reported as
        None, so "no data" is not confused with "0% covered".
        """
        if not drafts:
            return None
        e, r, c = (sum(d.parts[i] for d in drafts) for i in range(3))
        return e, r, c

    @staticmethod
    def _ranking_coverage(
        sel: _Selection, total: tuple[float, float, float] | None
    ) -> dict[str, float | None]:
        """Share of each part of the ranking (and of the whole) that the selection holds."""
        keys = ("episode_score_coverage", "replay_score_coverage", "comment_score_coverage")
        out: dict[str, float | None] = dict.fromkeys(keys)
        out["ranking_coverage"] = None
        if total is None:
            return out
        for key, got, all_ in zip(keys, sel.parts, total, strict=True):
            out[key] = got / all_ if all_ > 0 else None
        whole = sum(total)
        out["ranking_coverage"] = sum(sel.parts) / whole if whole > 0 else None
        return out

    def _coverage(
        self,
        drafts: list[_Draft],
        replay_total: float,
        parts_total: tuple[float, float, float] | None,
    ) -> list[CoveragePoint]:
        points = []
        for minutes in sorted(set(self.cfg.checkpoints_minutes)):
            sel = self._select(drafts, minutes * 60.0)
            points.append(
                CoveragePoint(
                    minutes=minutes,
                    moments=sum(sel.selected),
                    episodes=len(sel.per_video),
                    seconds=sel.seconds,
                    replay_coverage=sel.estimated / replay_total if replay_total else None,
                    **self._ranking_coverage(sel, parts_total),
                )
            )
        return points

    # ------------------------------------------------------------------ output

    @staticmethod
    def _compiled(i: int, d: _Draft, selected: bool, cumulative: float) -> CompiledMoment:
        m = d.moment
        return CompiledMoment(
            position=i + 1,
            tier=d.tier,
            selected=selected,
            cumulative_seconds=cumulative,
            video_id=d.result.video.id,
            video_title=d.result.video.title,
            episode_rank=m.rank,
            interval=m.interval,
            url=m.url,
            title=m.title,
            duration_seconds=d.duration,
            episode_score=m.final_score,
            replay_share=d.share,
            time_share=d.time_share,
            concentration=d.concentration,
            estimated_replay_views=d.estimated,
            unique_authors=m.unique_authors,
            total_likes=m.total_likes,
            total_replies=m.total_replies,
            replay_signal=d.replay_signal,
            comment_signal=d.comment_signal,
            global_score=d.global_score,
            transcript_excerpt=m.transcript_excerpt,
            justification=m.justification,
        )

    @staticmethod
    def _channels(
        results: Sequence[AnalysisResult], channels: Mapping[str, Channel]
    ) -> list[ChannelSummary]:
        """Channels of the analyzed episodes, the one with most episodes first."""
        counts = Counter(r.video.channel_id for r in results)
        out = []
        for cid, n in counts.most_common():
            ch = channels.get(cid)
            out.append(
                ChannelSummary(
                    id=cid,
                    title=ch.title if ch else cid,
                    url=f"https://www.youtube.com/channel/{cid}",
                    thumbnail_url=ch.thumbnail_url if ch else "",
                    episodes=n,
                )
            )
        return out

    @staticmethod
    def _episodes(
        results: Sequence[AnalysisResult],
        moments: Sequence[CompiledMoment],
        channels: Mapping[str, Channel],
    ) -> list[EpisodeSummary]:
        out = []
        for r in results:
            mine = [m for m in moments if m.video_id == r.video.id]
            chosen = [m for m in mine if m.selected]
            shares = [m.replay_share for m in mine if m.replay_share is not None]
            concs = [m.concentration for m in mine if m.concentration is not None]
            has_curve = r.heatmap is not None and bool(r.heatmap.points)
            out.append(
                EpisodeSummary(
                    video_id=r.video.id,
                    title=r.video.title,
                    url=r.video.url,
                    channel_id=r.video.channel_id,
                    channel_title=(
                        ch.title if (ch := channels.get(r.video.channel_id)) else r.video.channel_id
                    ),
                    thumbnail_url=f"https://i.ytimg.com/vi/{r.video.id}/mqdefault.jpg",
                    published_at=r.video.published_at,
                    duration_seconds=r.video.duration_seconds,
                    view_count=r.video.view_count,
                    has_heatmap=has_curve,
                    moments=len(mine),
                    highlights=sum(m.tier is Tier.HIGHLIGHT for m in mine),
                    selected=len(chosen),
                    selected_seconds=sum(m.duration_seconds for m in chosen),
                    max_concentration=max(concs, default=None),
                    top_replay_share=max(shares, default=None),
                    covered_replay_share=(
                        sum(m.replay_share or 0.0 for m in chosen) if has_curve else None
                    ),
                    heatmap=r.heatmap,
                )
            )
        return sorted(out, key=lambda e: (e.selected_seconds, e.view_count or 0), reverse=True)
