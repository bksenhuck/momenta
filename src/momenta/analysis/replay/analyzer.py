"""Criterion 4 - 'Most Replayed' peaks.

Input: ``ReplayHeatmap`` (relative 0..1 intensity per bin; YouTube provides
100 bins per video, so the resolution is ``duration/100``).

Algorithm (``replay-1.0``):

1. Ignore the initial bins (``ignore_first_seconds``).
2. ``baseline`` = median intensity; threshold = max(``min_intensity``,
   the ``peak_quantile`` quantile).
3. Contiguous bins above the threshold (tolerating ``merge_gap_bins`` below it)
   form a region.
4. ``raw`` = prominence ``(peak − baseline) / (1 − baseline)`` ∈ [0, 1] -
   already relative, ``identity`` normalization.
5. Confidence reflects localization precision:
   ``min(1, precise_bin_seconds / bin_width)``.
"""

from __future__ import annotations

import numpy as np

from momenta.analysis.common import format_seconds
from momenta.analysis.replay.config import ReplayConfig
from momenta.core.models import (
    CandidateMoment,
    Criterion,
    CriterionResult,
    CriterionStatus,
    ReplayEvidence,
    ReplayHeatmap,
    TimeInterval,
    Video,
)

VERSION = "replay-1.0"


class ReplayAnalyzer:
    criterion = Criterion.REPLAY
    version = VERSION

    def __init__(self, config: ReplayConfig) -> None:
        self.config = config

    def analyze(self, video: Video, heatmap: ReplayHeatmap | None) -> CriterionResult:
        cfg = self.config
        if not cfg.enabled:
            return CriterionResult.not_ok(
                video.id,
                self.criterion,
                CriterionStatus.DISABLED,
                VERSION,
                "disabled (unofficial source; enable replay.enabled)",
            )
        if heatmap is None or len(heatmap.points) < 3:
            return CriterionResult.not_ok(
                video.id,
                self.criterion,
                CriterionStatus.UNAVAILABLE,
                VERSION,
                "video has no Most Replayed data",
            )

        points = [p for p in heatmap.points if p.end > cfg.ignore_first_seconds]
        values = np.array([p.intensity for p in points])
        baseline = float(np.median(values))
        threshold = max(cfg.min_intensity, float(np.quantile(values, cfg.peak_quantile)))
        bin_width = float(np.median([p.end - p.start for p in points]))
        confidence = min(1.0, cfg.precise_bin_seconds / bin_width) if bin_width > 0 else 0.0

        regions: list[list[int]] = []
        for i, v in enumerate(values):
            if v < threshold:
                continue
            if regions and i - regions[-1][-1] <= cfg.merge_gap_bins + 1:
                regions[-1].append(i)
            else:
                regions.append([i])

        candidates: list[CandidateMoment] = []
        for region in regions:
            idx = list(range(region[0], region[-1] + 1))
            seg = values[idx]
            peak_i = idx[int(np.argmax(seg))]
            peak = float(values[peak_i])
            prominence = max(0.0, (peak - baseline) / (1 - baseline)) if baseline < 1 else 0.0
            ev = ReplayEvidence(
                peak_intensity=round(peak, 4),
                mean_intensity=round(float(seg.mean()), 4),
                peak_second=round((points[peak_i].start + points[peak_i].end) / 2, 1),
                baseline=round(baseline, 4),
            )
            candidates.append(
                CandidateMoment(
                    video_id=video.id,
                    criterion=self.criterion,
                    interval=TimeInterval(start=points[idx[0]].start, end=points[idx[-1]].end),
                    raw_score=round(prominence, 6),
                    score=round(min(1.0, prominence), 6),
                    confidence=round(confidence, 4),
                    evidence_count=len(idx),
                    justification=(
                        f"Most Replayed peak {peak:.2f} at {format_seconds(ev.peak_second)} "
                        f"(video median {baseline:.2f})"
                    ),
                    algorithm_version=VERSION,
                    evidence=ev,
                )
            )
        candidates.sort(key=lambda c: -c.score)
        return CriterionResult(
            video_id=video.id,
            criterion=self.criterion,
            status=CriterionStatus.OK,
            algorithm_version=VERSION,
            candidates=tuple(candidates[: cfg.max_regions]),
            diagnostics={
                "bins": len(heatmap.points),
                "bin_seconds": round(bin_width, 1),
                "baseline": round(baseline, 4),
                "threshold": round(threshold, 4),
                "regions": len(regions),
                "source": heatmap.source,
            },
        )
