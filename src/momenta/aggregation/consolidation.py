"""Temporal consolidation: candidates from different criteria -> moment groups.

See the ``Consolidator.group`` docstring for the merge rules.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from momenta.aggregation.config import AggregationConfig
from momenta.core.models import (
    CandidateMoment,
    Criterion,
    ReplayEvidence,
    TimeInterval,
    Transcript,
)

TopicSimilarity = Callable[[str, str], float]

# Localization precision of each criterion (higher = more precise).
PRECISION_ORDER: tuple[Criterion, ...] = (
    Criterion.TIMESTAMPS,
    Criterion.SEMANTIC,
    Criterion.ENGAGEMENT,
    Criterion.REPLAY,
)

REPLAY_PEAK_LEAD = 10.0  # context before the replay peak
REPLAY_PEAK_TAIL = 20.0


@dataclass
class MomentGroup:
    members: list[CandidateMoment] = field(default_factory=list)

    @property
    def span(self) -> TimeInterval:
        iv = self.members[0].interval
        for m in self.members[1:]:
            iv = iv.union(m.interval)
        return iv

    def add(self, c: CandidateMoment) -> None:
        self.members.append(c)

    def anchor(self) -> CandidateMoment:
        """Strongest candidate of the most precise criterion present.

        Anchoring on it (instead of uniting all of the criterion's intervals) keeps
        neighboring regions from chaining into multi-minute moments.
        """
        present = {m.criterion for m in self.members}
        for crit in PRECISION_ORDER:
            if crit in present:
                same = [m for m in self.members if m.criterion is crit]
                return max(same, key=lambda m: (m.score, -m.interval.start))
        return max(self.members, key=lambda m: m.score)

    def core_interval(self) -> TimeInterval:
        return self.anchor().interval

    def anchor_second(self) -> float:
        """The point of the moment the audience highlighted (start of the shown excerpt)."""
        a = self.anchor()
        peak = getattr(a.evidence, "peak_second", None)
        return float(peak) if peak is not None else a.interval.start


class Consolidator:
    def __init__(
        self,
        config: AggregationConfig,
        transcript: Transcript | None = None,
        topic_similarity: TopicSimilarity | None = None,
    ) -> None:
        self.config = config
        self.transcript = transcript
        self.topic_similarity = topic_similarity

    def _same_topic(self, a: TimeInterval, b: TimeInterval) -> bool:
        thr = self.config.topic_split_similarity
        if thr is None or self.transcript is None or self.topic_similarity is None:
            return True
        ta = self.transcript.text_between(a.start, a.end)
        tb = self.transcript.text_between(b.start, b.end)
        if not ta or not tb:
            return True
        return self.topic_similarity(ta, tb) >= thr

    def group(self, candidates: list[CandidateMoment]) -> list[MomentGroup]:
        """Sweep by start time. A candidate joins the current group if it:

        1. overlaps ``overlap_merge_ratio`` of the shorter interval (same moment,
           different signals) - always merged; or
        2. is within ``merge_gap_seconds``, the union fits in
           ``max_moment_seconds`` and the excerpts talk about the same subject
           (``topic_split_similarity``) - avoids merging subjects by proximity alone.
        """
        cfg = self.config
        groups: list[MomentGroup] = []
        for c in sorted(candidates, key=lambda x: (x.interval.start, x.interval.end)):
            if groups:
                g = groups[-1]
                core = g.core_interval()
                shorter = min(core.duration, c.interval.duration) or 1.0
                overlap_ratio = core.overlap(c.interval) / shorter
                if overlap_ratio >= cfg.overlap_merge_ratio:
                    g.add(c)
                    continue
                union = g.span.union(c.interval)
                if (
                    g.span.gap_to(c.interval) <= cfg.merge_gap_seconds
                    and union.duration <= cfg.max_moment_seconds
                    and self._same_topic(core, c.interval)
                ):
                    g.add(c)
                    continue
            groups.append(MomentGroup([c]))
        return groups

    def final_interval(self, group: MomentGroup, video_duration: float) -> TimeInterval:
        cfg = self.config
        iv = self._include_replay_peak(group, group.core_interval())
        if iv.duration > cfg.max_moment_seconds:
            # trim around the start (where the audience marks the moment)
            iv = TimeInterval(start=iv.start, end=iv.start + cfg.max_moment_seconds)
        if iv.duration < cfg.min_moment_seconds:
            missing = cfg.min_moment_seconds - iv.duration
            start = max(0.0, iv.start - missing * 0.2)  # more context after than before
            iv = TimeInterval(start=start, end=start + max(cfg.min_moment_seconds, iv.end - start))
        if cfg.snap_to_transcript and self.transcript and self.transcript.segments:
            iv = self._snap(iv)
        pad = cfg.edge_padding_seconds
        if pad > 0:  # a little air on both edges so the cut never starts/ends mid-word
            iv = TimeInterval(start=max(0.0, iv.start - pad), end=iv.end + pad)
        return iv.clip(video_duration) if video_duration > 0 else iv

    def _include_replay_peak(self, group: MomentGroup, iv: TimeInterval) -> TimeInterval:
        """Make sure the Most Replayed peak that belongs to the moment is in the interval.

        Without this, anchoring on timestamps could show an excerpt that ends before
        the peak that justified the moment.
        """
        peaks = [
            (m.score, m.evidence.peak_second)
            for m in group.members
            if m.criterion is Criterion.REPLAY and isinstance(m.evidence, ReplayEvidence)
        ]
        if not peaks:
            return iv
        peak = max(peaks)[1]
        if iv.start <= peak <= iv.end:
            return iv
        max_len = self.config.max_moment_seconds
        lo = min(iv.start, peak - REPLAY_PEAK_LEAD)
        hi = max(iv.end, peak + REPLAY_PEAK_TAIL)
        if hi - lo > max_len:  # keep the peak; trim the opposite side
            if peak > iv.end:
                lo = hi - max_len
            else:
                hi = lo + max_len
        return TimeInterval(start=max(0.0, lo), end=hi)

    def _snap(self, iv: TimeInterval, tolerance: float = 10.0) -> TimeInterval:
        """Snap to segment boundaries (never cut a sentence in half)."""
        assert self.transcript is not None
        start, end = iv.start, iv.end
        for s in self.transcript.segments:
            if s.start <= start < s.end and start - s.start <= tolerance:
                start = s.start
            if s.start < end <= s.end and s.end - end <= tolerance:
                end = s.end
        return TimeInterval(start=start, end=max(start, end))
