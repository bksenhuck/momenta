"""Cross-episode compilation: replay metrics, tiers, ordering and duration budget."""

from __future__ import annotations

import csv
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

import factories as f
from momenta.compilation import (
    Compilation,
    CompilationBuilder,
    CompilationConfig,
    Tier,
    replay_share,
)
from momenta.core.models import (
    AnalysisResult,
    Channel,
    FinalMoment,
    HeatmapPoint,
    ReplayHeatmap,
    TimeInterval,
)
from momenta.reporting import ReportService

NOW = datetime(2026, 12, 1, tzinfo=UTC)


def curve(vid: str, duration: int, peaks: dict[int, float], base: float = 0.1) -> ReplayHeatmap:
    """100 bins; ``peaks`` maps bin index -> intensity."""
    step = duration / 100
    return ReplayHeatmap(
        video_id=vid,
        source="test",
        points=tuple(
            HeatmapPoint(start=i * step, end=(i + 1) * step, intensity=peaks.get(i, base))
            for i in range(100)
        ),
    )


def moment(
    vid: str, rank: int, start: float, end: float, score: float = 0.8, **kw: object
) -> FinalMoment:
    return FinalMoment(
        rank=rank,
        video_id=vid,
        interval=TimeInterval(start=start, end=end),
        title=f"{vid} #{rank}",
        url=f"https://www.youtube.com/watch?v={vid}&t={int(start)}s",
        final_score=score,
        criterion_scores={},
        effective_weights={},
        criteria_present=(),
        justification="test",
        sources=(),
        **kw,  # type: ignore[arg-type]
    )


def analysis(
    vid: str,
    moments: list[FinalMoment],
    *,
    views: int | None = 100_000,
    duration: int = 1000,
    heatmap: ReplayHeatmap | None = None,
) -> AnalysisResult:
    return AnalysisResult(
        video=f.video(vid, duration=duration, view_count=views, title=f"Episode {vid}"),
        generated_at=NOW,
        moments=tuple(moments),
        criteria={},
        weights={},
        transcript_available=True,
        heatmap=heatmap,
        fingerprint="fp",
    )


def build(results: list[AnalysisResult], **cfg: object) -> Compilation:
    target = cfg.pop("target_minutes", None)
    config = CompilationConfig(target_minutes=target, **cfg)  # type: ignore[arg-type]
    return CompilationBuilder(config).build(results, now=NOW)


# ---------------------------------------------------------------------- replay share


def test_replay_share_is_area_inside_interval() -> None:
    hm = curve("a", 1000, {50: 1.0}, base=0.0)  # all area in bin 50 = [500, 510)
    assert replay_share(hm, TimeInterval(start=500, end=510)) == pytest.approx(1.0)
    assert replay_share(hm, TimeInterval(start=505, end=600)) == pytest.approx(0.5)
    assert replay_share(hm, TimeInterval(start=0, end=400)) == 0.0
    assert replay_share(None, TimeInterval(start=0, end=10)) is None
    flat = curve("a", 1000, {}, base=0.0)
    assert replay_share(flat, TimeInterval(start=0, end=10)) is None


# ---------------------------------------------------------------------- ranking


def test_concentrated_peak_in_smaller_episode_beats_bigger_episode() -> None:
    # big: 400k views, moment holds a modest share; small: 100k views, sharp peak
    big = analysis(
        "big",
        [moment("big", 1, 500, 540, score=1.0)],
        views=400_000,
        heatmap=curve("big", 1000, {50: 1.0, 51: 1.0, 52: 1.0, 53: 1.0}, base=0.25),
    )
    small = analysis(
        "small",
        [moment("small", 1, 300, 320, score=1.0)],
        views=100_000,
        heatmap=curve("small", 1000, {30: 1.0, 31: 1.0}, base=0.01),
    )
    c = build([big, small])
    by_id = {m.video_id: m for m in c.moments}
    assert by_id["small"].replay_share > 0.6
    assert by_id["small"].estimated_replay_views > by_id["big"].estimated_replay_views
    assert [m.video_id for m in c.moments] == ["small", "big"]
    assert all(m.tier is Tier.HIGHLIGHT for m in c.moments)
    assert by_id["small"].concentration == pytest.approx(
        by_id["small"].replay_share / by_id["small"].time_share
    )


def test_highlights_first_then_fill_by_global_score() -> None:
    hm = curve("a", 1000, {10: 1.0}, base=0.05)
    a = analysis(
        "a",
        [
            moment("a", 1, 100, 110, score=0.5),  # sharp replay peak -> highlight
            moment("a", 2, 600, 640, score=1.0, unique_authors=3),
        ],
        heatmap=hm,
    )
    b = analysis(  # no curve: competes on comments + episode score only
        "b",
        [moment("b", 1, 0, 40, score=1.0, unique_authors=80, total_likes=900, total_replies=40)],
        heatmap=None,
    )
    c = build([a, b])
    assert [(m.video_id, m.tier) for m in c.moments] == [
        ("a", Tier.HIGHLIGHT),
        ("b", Tier.FILL),
        ("a", Tier.FILL),
    ]
    no_curve = c.moments[1]
    assert no_curve.replay_share is None and no_curve.replay_signal is None
    assert no_curve.global_score > c.moments[2].global_score
    assert c.moments[0].position == 1 and c.moments[2].position == 3


def test_duration_budget_is_filled_greedily() -> None:
    a = analysis(
        "a",
        [
            moment("a", 1, 0, 120, score=1.0),  # 2 min
            moment("a", 2, 200, 500, score=0.9),  # 5 min: does not fit in 4 min
            moment("a", 3, 600, 690, score=0.8),  # 1.5 min: fits after skipping #2
        ],
    )
    c = build([a], target_minutes=4)
    assert [m.selected for m in c.moments] == [True, False, True]
    assert [m.cumulative_seconds for m in c.moments] == [120, 120, 210]
    assert c.selected_seconds == 210
    assert c.target_seconds == 240
    assert c.total_seconds == 510


def test_max_moments_per_video() -> None:
    a = analysis("a", [moment("a", i, i * 100, i * 100 + 30) for i in range(1, 5)])
    b = analysis("b", [moment("b", 1, 0, 30, score=0.1)])
    c = build([a, b], max_moments_per_video=2)
    chosen = [m.video_id for m in c.moments if m.selected]
    assert chosen.count("a") == 2 and chosen.count("b") == 1


def test_coverage_table_and_episode_summary() -> None:
    hm = curve("a", 1000, {10: 1.0, 80: 1.0}, base=0.0)
    a = analysis(
        "a",
        [moment("a", 1, 100, 110), moment("a", 2, 800, 810)],
        views=1000,
        heatmap=hm,
    )
    b = analysis("b", [moment("b", 1, 0, 60)], views=1000, heatmap=None)
    c = build([a, b], checkpoints_minutes=[1, 2])
    one, two = c.coverage
    assert (one.minutes, two.minutes) == (1, 2)
    assert one.seconds <= 60 and two.seconds == 80
    # only episode "a" has a curve: its 1000 views are the replay total
    assert two.replay_coverage == pytest.approx(1.0)
    ep_a = next(e for e in c.episodes if e.video_id == "a")
    assert ep_a.has_heatmap and ep_a.highlights == 2
    assert ep_a.covered_replay_share == pytest.approx(1.0)
    ep_b = next(e for e in c.episodes if e.video_id == "b")
    assert not ep_b.has_heatmap and ep_b.covered_replay_share is None


def test_ranking_coverage_splits_the_global_score_into_its_parts() -> None:
    hm = curve("a", 1000, {10: 1.0, 80: 1.0}, base=0.0)
    a = analysis("a", [moment("a", 1, 100, 130), moment("a", 2, 800, 830)], views=1000, heatmap=hm)
    b = analysis("b", [moment("b", 1, 0, 30, score=0.5)], views=10, heatmap=None)
    c = build([a, b], checkpoints_minutes=[1, 5])
    small, everything = c.coverage
    assert everything.moments == 3
    for key in (
        "episode_score_coverage",
        "replay_score_coverage",
        "comment_score_coverage",
        "ranking_coverage",
    ):
        assert getattr(everything, key) in (None, pytest.approx(1.0))
        value = getattr(small, key)
        assert value is None or 0.0 <= value <= 1.0
    assert 0.0 < small.ranking_coverage < 1.0  # 2 of the 3 moments fit in 1 min
    # episode part: the two "a" moments (0.8 + 0.8) out of 0.8 + 0.8 + 0.5
    assert small.episode_score_coverage == pytest.approx(1.6 / 2.1)
    assert small.replay_score_coverage == pytest.approx(1.0)  # only "a" has a curve
    assert c.ranking_coverage is not None


def test_ranking_coverage_without_any_replay_curve() -> None:
    a = analysis("a", [moment("a", 1, 0, 30)], heatmap=None)
    c = build([a], checkpoints_minutes=[1])
    (point,) = c.coverage
    assert point.replay_score_coverage is None and point.replay_coverage is None
    assert point.ranking_coverage == pytest.approx(1.0)


def test_default_name_is_stable_for_the_same_set() -> None:
    a, b = analysis("a", []), analysis("b", [])
    assert build([a, b]).name == build([b, a]).name
    assert build([a, b]).name.startswith("2026-12-01_2-episodes_")


# ---------------------------------------------------------------------- reports


def test_compilation_reports(tmp_path: Path) -> None:
    hm = curve("a", 1000, {10: 1.0}, base=0.05)
    a = analysis("a", [moment("a", 1, 100, 110)], heatmap=hm)
    b = analysis("b", [moment("b", 1, 0, 60)])
    compilation = build([a, b], target_minutes=1)
    svc = ReportService(tmp_path)
    paths = svc.write_compilation(compilation, ["html", "json", "csv"])
    cdir = tmp_path / "consolidated" / compilation.name
    assert {p.name for p in paths} >= {"report.html", "report.json", "moments.csv"}
    html = (cdir / "report.html").read_text()
    assert "Replay highlights" in html and "Duration vs. coverage" in html
    rows = list(csv.DictReader((cdir / "moments.csv").open()))
    assert [r["tier"] for r in rows] == ["highlight", "fill"]
    assert rows[0]["selected"] == "1"
    assert json.loads((cdir / "report.json").read_text())["name"] == compilation.name
    index = (tmp_path / "index.html").read_text()
    assert f"consolidated/{compilation.name}/report.html" in index


def test_compilation_shows_channel_header(tmp_path: Path) -> None:
    logo = "https://yt3.ggpht.com/logo=s240"
    channel = Channel(id="UCtest", title="Podcast", uploads_playlist_id="UU", thumbnail_url=logo)
    results = [analysis("a", [moment("a", 1, 0, 60)]), analysis("b", [moment("b", 1, 0, 60)])]
    compilation = CompilationBuilder(CompilationConfig()).build(
        results, channels={"UCtest": channel}, now=NOW
    )
    [summary] = compilation.channels
    assert (summary.title, summary.thumbnail_url, summary.episodes) == ("Podcast", logo, 2)
    ReportService(tmp_path).write_compilation(compilation, ["html"])
    html = (tmp_path / "consolidated" / compilation.name / "report.html").read_text()
    assert html.index(logo) < html.index("Analyzed episodes")
