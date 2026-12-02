"""Scoring rules: per-criterion normalization and weighted combination.

Pure functions with no infrastructure dependencies. The formulas are documented
in detail in ``docs/scoring.md``.

Normalization (within one video and one criterion)
--------------------------------------------------
Each criterion's raw scores have different scales and distributions
(author counts, long-tailed likes, already-relative intensities).
So that no criterion dominates merely by scale:

* ``log_robust`` (default): ``x' = log1p(x)``; reference = the ``q`` percentile of
  ``x'`` when there are enough candidates, otherwise the maximum; ``s = min(1, x'/ref)``.
  ``log1p`` compresses skewed distributions (a few viral comments);
  the percentile keeps a single outlier from crushing the rest.
* ``log_max``: ``log1p(x) / max(log1p(x))``.
* ``identity``: the value is already in [0, 1] (e.g. Most Replayed intensity).

Combination
----------
``final = Σ_c w_c · s_c / Σ_{c available} w_c``

An *unavailable* criterion (``None``: disabled, no data, failed) leaves the
denominator - the remaining weights are renormalized keeping their proportions.
An *available* criterion that did not identify the moment contributes ``0`` - that
is evidence of absence, not missing data.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import StrEnum

import numpy as np

from momenta.core.models import Criterion


class NormalizationMethod(StrEnum):
    LOG_ROBUST = "log_robust"
    LOG_MAX = "log_max"
    IDENTITY = "identity"


def normalize_scores(
    raw: Sequence[float],
    method: NormalizationMethod = NormalizationMethod.LOG_ROBUST,
    *,
    quantile: float = 0.95,
    min_count_for_quantile: int = 10,
) -> list[float]:
    """Normalize non-negative raw scores to [0, 1]."""
    if not raw:
        return []
    arr = np.asarray(raw, dtype=float)
    if np.any(arr < 0) or not np.all(np.isfinite(arr)):
        raise ValueError("raw scores must be finite and non-negative")

    if method is NormalizationMethod.IDENTITY:
        return [float(v) for v in np.clip(arr, 0.0, 1.0)]

    logged = np.log1p(arr)
    if method is NormalizationMethod.LOG_ROBUST and len(arr) >= min_count_for_quantile:
        ref = float(np.quantile(logged, quantile))
    else:
        ref = float(logged.max())
    if ref <= 0:
        return [0.0] * len(arr)
    return [float(v) for v in np.clip(logged / ref, 0.0, 1.0)]


def validate_weights(weights: Mapping[Criterion, float]) -> dict[Criterion, float]:
    """Validate weights and normalize them to sum to 1 (proportions preserved)."""
    if any(w < 0 for w in weights.values()):
        raise ValueError("weights cannot be negative")
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("at least one weight must be positive")
    return {c: w / total for c, w in weights.items()}


def effective_weights(
    weights: Mapping[Criterion, float], available: set[Criterion]
) -> dict[Criterion, float]:
    """Renormalize the weights considering only available criteria."""
    usable = {c: w for c, w in weights.items() if c in available and w > 0}
    total = sum(usable.values())
    if total <= 0:
        return {}
    return {c: w / total for c, w in usable.items()}


def combine_scores(
    scores: Mapping[Criterion, float | None], weights: Mapping[Criterion, float]
) -> tuple[float, dict[Criterion, float]]:
    """Combine per-criterion scores; ``None`` = unavailable criterion.

    Returns ``(final_score, effective_weights_used)``.
    """
    available = {c for c, s in scores.items() if s is not None}
    eff = effective_weights(weights, available)
    final = sum(eff[c] * float(scores[c] or 0.0) for c in eff)
    return min(1.0, max(0.0, final)), eff
