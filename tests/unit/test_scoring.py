from __future__ import annotations

import math

import pytest

from momenta.core.models import Criterion
from momenta.core.scoring import (
    NormalizationMethod,
    combine_scores,
    effective_weights,
    normalize_scores,
    validate_weights,
)

W = {
    Criterion.TIMESTAMPS: 0.35,
    Criterion.SEMANTIC: 0.25,
    Criterion.ENGAGEMENT: 0.2,
    Criterion.REPLAY: 0.2,
}


def test_normalize_empty_and_zeros() -> None:
    assert normalize_scores([]) == []
    assert normalize_scores([0, 0]) == [0.0, 0.0]


def test_normalize_single_is_one() -> None:
    assert normalize_scores([7.0]) == [1.0]


def test_log_compresses_skewed_distribution() -> None:
    raw = [1, 2, 3, 1000]
    linear_second = 3 / 1000
    s = normalize_scores(raw, NormalizationMethod.LOG_MAX)
    assert s[-1] == 1.0
    assert s[2] > 10 * linear_second  # without log the 3rd would be crushed (0.003)


def test_robust_reference_limits_single_outlier() -> None:
    raw = [5.0] * 19 + [10_000.0]
    robust = normalize_scores(raw, NormalizationMethod.LOG_ROBUST, quantile=0.9)
    plain = normalize_scores(raw, NormalizationMethod.LOG_MAX)
    assert robust[0] > plain[0]
    assert all(0 <= v <= 1 for v in robust)


def test_identity_clips() -> None:
    assert normalize_scores([0.2, 1.5], NormalizationMethod.IDENTITY) == [0.2, 1.0]


def test_rejects_negative() -> None:
    with pytest.raises(ValueError):
        normalize_scores([-1.0])


def test_validate_weights() -> None:
    norm = validate_weights({Criterion.TIMESTAMPS: 2, Criterion.REPLAY: 2})
    assert norm[Criterion.TIMESTAMPS] == 0.5
    with pytest.raises(ValueError):
        validate_weights({Criterion.TIMESTAMPS: -1})
    with pytest.raises(ValueError):
        validate_weights({Criterion.TIMESTAMPS: 0})


def test_missing_criterion_redistributes_weights() -> None:
    scores: dict[Criterion, float | None] = {
        Criterion.TIMESTAMPS: 1.0,
        Criterion.SEMANTIC: 1.0,
        Criterion.ENGAGEMENT: 1.0,
        Criterion.REPLAY: None,
    }
    final, eff = combine_scores(scores, W)
    assert final == pytest.approx(1.0)  # not penalized for the missing criterion
    assert Criterion.REPLAY not in eff
    assert sum(eff.values()) == pytest.approx(1.0)
    assert eff[Criterion.TIMESTAMPS] == pytest.approx(0.35 / 0.8)


def test_available_but_absent_counts_as_zero() -> None:
    scores: dict[Criterion, float | None] = {
        Criterion.TIMESTAMPS: 1.0,
        Criterion.SEMANTIC: 0.0,
        Criterion.ENGAGEMENT: 0.0,
        Criterion.REPLAY: 0.0,
    }
    final, _ = combine_scores(scores, W)
    assert final == pytest.approx(0.35)


def test_no_available_criteria() -> None:
    final, eff = combine_scores(dict.fromkeys(Criterion), W)
    assert final == 0.0 and eff == {}


def test_effective_weights_preserve_proportions() -> None:
    eff = effective_weights(W, {Criterion.TIMESTAMPS, Criterion.SEMANTIC})
    assert math.isclose(eff[Criterion.TIMESTAMPS] / eff[Criterion.SEMANTIC], 0.35 / 0.25)
