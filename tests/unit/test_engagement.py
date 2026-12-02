from __future__ import annotations

import pytest

import factories as f
from momenta.analysis.engagement import EngagementAnalyzer, EngagementConfig, inverse_simpson
from momenta.core.models import Criterion, CriterionStatus, EngagementEvidence


def test_inverse_simpson() -> None:
    assert inverse_simpson([1] * 10) == pytest.approx(10)
    assert inverse_simpson([10]) == pytest.approx(1)
    assert inverse_simpson([]) == 0
    assert 1 < inverse_simpson([8, 1, 1]) < 3


def _run(comments, groups):  # type: ignore[no-untyped-def]
    cands = [
        f.candidate(Criterion.TIMESTAMPS, i * 100, i * 100 + 30, comment_ids=g)
        for i, g in enumerate(groups)
    ]
    return EngagementAnalyzer(EngagementConfig()).analyze(f.video(), f.collection(comments), cands)


def test_diverse_participation_beats_single_user_volume() -> None:
    mono = [f.comment(f"texto {i}", "mesmo", likes=10) for i in range(10)]
    diverse = [f.comment(f"texto {i}", f"p{i}", likes=10) for i in range(10)]
    res = _run(mono + diverse, [tuple(c.id for c in mono), tuple(c.id for c in diverse)])
    by_start = sorted(res.candidates, key=lambda c: c.interval.start)
    mono_c, div_c = by_start
    assert isinstance(mono_c.evidence, EngagementEvidence)
    assert mono_c.evidence.effective_authors == pytest.approx(1)
    assert mono_c.evidence.likes_dedup == 10  # likes do not add up for the same author
    assert isinstance(div_c.evidence, EngagementEvidence)
    assert div_c.evidence.likes_dedup == 100
    assert div_c.score > mono_c.score


def test_replies_and_reply_authors_counted() -> None:
    c = f.comment(
        "ponto", "a", likes=5, replies=[("concordo", "b"), ("eu também", "c"), ("+1", "b")]
    )
    res = _run([c], [(c.id,)])
    ev = res.candidates[0].evidence
    assert isinstance(ev, EngagementEvidence)
    assert ev.unique_reply_authors == 2
    assert ev.reply_count == 3
    assert ev.effective_authors > 1


def test_duplicate_groups_are_measured_once() -> None:
    c = f.comment("x", "a")
    res = _run([c], [(c.id,), (c.id,)])
    assert len(res.candidates) == 1


def test_unavailable_without_comments() -> None:
    res = EngagementAnalyzer(EngagementConfig()).analyze(f.video(), None, [])
    assert res.status is CriterionStatus.UNAVAILABLE


def test_no_groups_yields_ok_without_candidates() -> None:
    res = _run([f.comment("x")], [])
    assert res.status is CriterionStatus.OK and res.candidates == ()
