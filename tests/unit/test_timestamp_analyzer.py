from __future__ import annotations

import factories as f
from momenta.analysis.timestamps import TimestampAnalyzer, TimestampConfig
from momenta.core.models import CriterionStatus, TimestampEvidence


def analyze(comments: list, duration: int = 3600, **cfg: object):  # type: ignore[no-untyped-def]
    return TimestampAnalyzer(TimestampConfig(**cfg)).analyze(  # type: ignore[arg-type]
        f.video(duration=duration), f.collection(comments)
    )


def test_groups_nearby_timestamps_into_one_region() -> None:
    res = analyze(
        [
            f.comment("12:45 sensacional", "a"),
            f.comment("12:50 morri de rir", "b"),
            f.comment("aos 13:05 kkkk", "c"),
            f.comment("40:00 também bom", "d"),
        ]
    )
    assert res.status is CriterionStatus.OK
    assert len(res.candidates) == 2
    top = res.candidates[0]
    assert isinstance(top.evidence, TimestampEvidence)
    assert top.evidence.unique_authors == 3
    assert top.interval.start == 765 - 5  # pre-roll
    assert top.interval.end == 785 + 45  # last mention + default duration
    assert top.score == 1.0


def test_window_is_configurable() -> None:
    comments = [f.comment("10:00", "a"), f.comment("10:40", "b")]
    assert len(analyze(comments, window_seconds=30).candidates) == 2
    assert len(analyze(comments, window_seconds=60).candidates) == 1


def test_region_span_is_capped_to_avoid_chaining() -> None:
    comments = [f.comment(f"{m}:00", f"a{m}") for m in range(10, 20)]  # a cada 60 s
    res = analyze(comments, window_seconds=60, max_region_span_seconds=120)
    assert len(res.candidates) >= 4


def test_same_author_counts_once_per_region() -> None:
    spam = [f.comment("12:45 !!!", "fanatico") for _ in range(1)] + [
        f.comment(f"12:4{i} de novo {i}", "fanatico") for i in range(5)
    ]
    diverse = [f.comment(f"30:0{i} muito bom", f"pessoa{i}") for i in range(3)]
    res = analyze(spam + diverse)
    by_start = sorted(res.candidates, key=lambda c: c.interval.start)
    single, many = by_start
    assert isinstance(single.evidence, TimestampEvidence)
    assert single.evidence.unique_authors == 1
    assert single.evidence.mention_count == 6
    assert many.score > single.score


def test_index_comment_is_downweighted() -> None:
    chapters = "\n".join(f"{m}:00 capítulo {m}" for m in range(0, 50, 5))
    res = analyze(
        [f.comment(chapters, "indexer"), f.comment("25:00 top", "x"), f.comment("25:10 sim", "y")]
    )
    assert res.diagnostics["index_comments"] == 1
    top = res.candidates[0]
    assert top.interval.start <= 1500 <= top.interval.end
    assert isinstance(top.evidence, TimestampEvidence)
    assert top.evidence.weighted_authors < 3


def test_out_of_range_and_invalid_are_reported_not_used() -> None:
    res = analyze([f.comment("1:59:00 e 10:99", "a"), f.comment("05:00", "b")], duration=1800)
    assert res.diagnostics["out_of_range_timestamps"] == 1
    assert res.diagnostics["invalid_timestamps"] == 1
    assert len(res.candidates) == 1


def test_timestamps_in_replies_count() -> None:
    c = f.comment("adorei", "a", replies=[("12:00 isso aqui", "b"), ("12:05 sim!", "c")])
    res = analyze([c])
    assert len(res.candidates) == 1
    assert res.candidates[0].evidence.unique_authors == 2  # type: ignore[union-attr]


def test_duplicate_comments_ignored() -> None:
    res = analyze([f.comment("12:00 top", "a"), f.comment("12:00 top", "a")])
    assert res.diagnostics["duplicate_comments_ignored"] == 1


def test_likes_increase_raw_score() -> None:
    base = analyze([f.comment("10:00 bom", "a"), f.comment("50:00 bom", "b", likes=500)])
    low, high = sorted(base.candidates, key=lambda c: c.raw_score)
    assert high.interval.start > low.interval.start


def test_edge_cases() -> None:
    assert analyze([]).candidates == ()
    res = TimestampAnalyzer(TimestampConfig()).analyze(f.video(), None)
    assert res.status is CriterionStatus.UNAVAILABLE
    disabled = TimestampAnalyzer(TimestampConfig()).analyze(
        f.video(), f.collection([], comments_disabled=True)
    )
    assert disabled.status is CriterionStatus.UNAVAILABLE
    off = TimestampAnalyzer(TimestampConfig(enabled=False)).analyze(f.video(), f.collection([]))
    assert off.status is CriterionStatus.DISABLED


def test_navigation_comments_are_ignored() -> None:
    coll = f.collection(
        [f.comment(f"O vídeo começa aos 10:0{i}", author=f"nav{i}") for i in range(5)]
        + [f.comment("25:10 que momento kkkk", author="a1")]
    )
    res = TimestampAnalyzer(TimestampConfig()).analyze(f.video(), coll)
    assert [c.evidence.peak_second for c in res.candidates] == [1510]  # type: ignore[union-attr]
    assert res.diagnostics["navigation_comments_ignored"] == 5


def test_interval_is_anchored_on_peak_not_whole_region() -> None:
    # mentions chained from 4:13 to 5:27; clear peak at 4:13
    comments = [f.comment("4:13 kkkk", author=f"p{i}") for i in range(5)]
    comments += [f.comment(f"{t} boa", author=f"x{t}") for t in ("4:40", "5:05", "5:27")]
    cfg = TimestampConfig(anchor_before_seconds=30, anchor_after_seconds=60)
    res = TimestampAnalyzer(cfg).analyze(f.video(), f.collection(comments))
    assert len(res.candidates) == 1
    iv = res.candidates[0].interval
    assert iv.start == 253 - cfg.pre_roll_seconds
    assert iv.end == 253 + 60 + cfg.default_moment_seconds  # does not reach 5:27 + 45 s
    assert res.candidates[0].evidence_count == 8  # every mention still counts
