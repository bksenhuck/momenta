from __future__ import annotations

import factories as f
from fakes import FakeReplayProvider
from momenta.analysis.replay import ReplayAnalyzer, ReplayConfig
from momenta.core.models import CriterionStatus, ReplayEvidence


def heatmap(values: list[float], duration: int = 1000):  # type: ignore[no-untyped-def]
    v = f.video(duration=duration)
    return v, FakeReplayProvider({v.id: values}).fetch_heatmap(v)


def test_detects_peaks_as_regions() -> None:
    values = [0.1] * 100
    values[40:43] = [0.8, 1.0, 0.7]
    values[80] = 0.6
    v, hm = heatmap(values)
    res = ReplayAnalyzer(ReplayConfig(enabled=True)).analyze(v, hm)
    assert res.status is CriterionStatus.OK
    top = res.candidates[0]
    assert top.interval.start == 400 and top.interval.end == 430
    assert isinstance(top.evidence, ReplayEvidence)
    assert top.evidence.peak_intensity == 1.0
    assert top.score == 1.0  # maximum prominence over a 0.1 baseline
    assert len(res.candidates) == 2


def test_ignores_intro_spike() -> None:
    values = [1.0, 0.9] + [0.1] * 98
    v, hm = heatmap(values)
    res = ReplayAnalyzer(ReplayConfig(enabled=True, ignore_first_seconds=25)).analyze(v, hm)
    assert all(c.interval.start >= 20 for c in res.candidates)


def test_confidence_reflects_resolution() -> None:
    values = [0.1] * 100
    values[50] = 1.0
    _, short = heatmap(values, duration=1000)  # 10 s bins
    _, long_ = heatmap(values, duration=9000)  # 90 s bins
    a = ReplayAnalyzer(ReplayConfig(enabled=True))
    assert a.analyze(f.video(duration=1000), short).candidates[0].confidence == 1.0
    assert a.analyze(f.video(duration=9000), long_).candidates[0].confidence < 0.4


def test_disabled_and_unavailable() -> None:
    v, hm = heatmap([0.5] * 100)
    assert ReplayAnalyzer(ReplayConfig()).analyze(v, hm).status is CriterionStatus.DISABLED
    assert (
        ReplayAnalyzer(ReplayConfig(enabled=True)).analyze(v, None).status
        is CriterionStatus.UNAVAILABLE
    )


def test_flat_curve_produces_no_prominent_peaks() -> None:
    v, hm = heatmap([0.5] * 100)
    res = ReplayAnalyzer(ReplayConfig(enabled=True)).analyze(v, hm)
    assert all(c.score == 0 for c in res.candidates)
