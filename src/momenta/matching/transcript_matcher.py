"""Matching topics (embeddings) to transcript excerpts.

The transcript is split into overlapping windows (``window_seconds`` with a
``stride_seconds`` step) aligned to segment boundaries, preserving timestamps.

For a cluster with centroid ``c`` and members ``M``:

* ``similarity`` = cos(c, best window).
* ``margin`` = similarity − best *non-adjacent* window (neighboring windows
  overlap and would naturally be similar). Generic topics ("ótimo episódio")
  are vaguely similar to everything => low margin.
* ``support`` = share of members whose own best window lies within
  ``support_tolerance_seconds`` of the chosen one. Penalizes mixed clusters.

``confidence = 0.4·sim_norm + 0.3·margin_norm + 0.3·support`` and the match is
accepted only if ``similarity ≥ min_similarity`` and ``margin ≥ min_margin``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from momenta.core.interfaces import Embedder
from momenta.core.models import SegmentMatch, TimeInterval, Transcript
from momenta.matching.config import MatchingConfig

FloatArray = npt.NDArray[np.float32]
MAX_EXCERPT_CHARS = 1200


@dataclass(frozen=True, slots=True)
class TranscriptWindow:
    start: float
    end: float
    text: str

    @property
    def midpoint(self) -> float:
        return (self.start + self.end) / 2


def build_windows(
    transcript: Transcript, window_seconds: float, stride_seconds: float
) -> list[TranscriptWindow]:
    segs = transcript.segments
    windows: list[TranscriptWindow] = []
    next_start = -1.0
    for i, seg in enumerate(segs):
        if seg.start < next_start:
            continue
        texts, end = [], seg.end
        for s in segs[i:]:
            texts.append(s.text.strip())
            end = s.end
            if end - seg.start >= window_seconds:
                break
        windows.append(TranscriptWindow(seg.start, end, " ".join(texts)))
        next_start = seg.start + stride_seconds
        if end >= segs[-1].end:
            break
    return windows


@dataclass(frozen=True, slots=True)
class MatchOutcome:
    match: SegmentMatch | None
    best_similarity: float
    reason: str | None = None


class TranscriptMatcher:
    def __init__(self, embedder: Embedder, config: MatchingConfig) -> None:
        self._embedder = embedder
        self._cfg = config
        self.windows: list[TranscriptWindow] = []
        self._transcript: Transcript | None = None
        self._emb: FloatArray = np.zeros((0, 1), dtype=np.float32)

    def index(self, transcript: Transcript) -> None:
        self._transcript = transcript
        self.windows = build_windows(transcript, self._cfg.window_seconds, self._cfg.stride_seconds)
        self._emb = (
            self._embedder.embed([w.text for w in self.windows], role="passage")
            if self.windows
            else np.zeros((0, 1), dtype=np.float32)
        )

    def similarities(self, vectors: FloatArray) -> FloatArray:
        result: FloatArray = vectors @ self._emb.T
        return result

    def match(self, centroid: FloatArray, members: FloatArray) -> MatchOutcome:
        cfg = self._cfg
        if not self.windows:
            return MatchOutcome(None, 0.0, "empty transcript")
        sims = self.similarities(centroid[None, :])[0]
        best = int(np.argmax(sims))
        best_sim = float(sims[best])
        best_mid = self.windows[best].midpoint

        far = [
            float(sims[j])
            for j, w in enumerate(self.windows)
            if abs(w.midpoint - best_mid) > cfg.window_seconds
        ]
        margin = best_sim - max(far) if far else best_sim

        if best_sim < cfg.min_similarity:
            return MatchOutcome(
                None, best_sim, f"similaridade {best_sim:.2f} < {cfg.min_similarity}"
            )
        if margin < cfg.min_margin:
            return MatchOutcome(
                None, best_sim, f"margin {margin:.3f} < {cfg.min_margin} (generic topic)"
            )

        member_best = np.argmax(self.similarities(members), axis=1)
        support = float(
            np.mean(
                [
                    abs(self.windows[int(j)].midpoint - best_mid) <= cfg.support_tolerance_seconds
                    for j in member_best
                ]
            )
        )
        sim_norm = min(
            1.0,
            max(0.0, (best_sim - cfg.min_similarity) / (cfg.similarity_full - cfg.min_similarity)),
        )
        margin_norm = min(1.0, margin / cfg.margin_full)
        confidence = 0.4 * sim_norm + 0.3 * margin_norm + 0.3 * support

        lo, hi = self._expand(sims, best)
        interval = TimeInterval(start=self.windows[lo].start, end=self.windows[hi].end)
        assert self._transcript is not None
        excerpt = self._transcript.text_between(interval.start, interval.end)
        return MatchOutcome(
            SegmentMatch(
                interval=interval,
                similarity=round(best_sim, 4),
                margin=round(margin, 4),
                confidence=round(min(1.0, confidence), 4),
                transcript_excerpt=excerpt[:MAX_EXCERPT_CHARS],
            ),
            best_sim,
        )

    def _expand(self, sims: FloatArray, best: int) -> tuple[int, int]:
        """Extend to contiguous windows that are almost as similar (same discussion)."""
        cfg = self._cfg
        floor = float(sims[best]) - cfg.expand_delta
        lo = hi = best
        while (
            lo > 0
            and sims[lo - 1] >= floor
            and self.windows[hi].end - self.windows[lo - 1].start <= cfg.max_match_seconds
        ):
            lo -= 1
        while (
            hi + 1 < len(self.windows)
            and sims[hi + 1] >= floor
            and self.windows[hi + 1].end - self.windows[lo].start <= cfg.max_match_seconds
        ):
            hi += 1
        return lo, hi
