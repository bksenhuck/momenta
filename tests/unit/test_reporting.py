from __future__ import annotations

import csv
from datetime import UTC, datetime
from pathlib import Path

import factories as f
from momenta.aggregation import AggregationConfig, MomentRanker
from momenta.core.models import AnalysisResult, Criterion, CriterionStatus, CriterionSummary
from momenta.reporting import ReportService
from momenta.reporting.html.writer import render_video
from momenta.reporting.json.writer import read_json
from momenta.reporting.service import episode_dirname, slugify

XSS = '<script>alert("x")</script>'


def _result(title: str = "Ep") -> AnalysisResult:
    c = f.comment(XSS, "a", likes=3)
    video = f.video(title=title)
    cand = f.candidate(Criterion.TIMESTAMPS, 100, 140, 0.9, comment_ids=(c.id,))
    moments = MomentRanker(AggregationConfig()).rank(
        video,
        [
            f.result(Criterion.TIMESTAMPS, [cand]),
            f.result(Criterion.REPLAY, status=CriterionStatus.DISABLED),
        ],
        f.transcript([(95, 150, XSS)]),
        f.collection([c]),
    )
    return AnalysisResult(
        video=video,
        generated_at=datetime.now(UTC),
        moments=tuple(moments),
        criteria={
            Criterion.TIMESTAMPS: CriterionSummary(
                criterion=Criterion.TIMESTAMPS,
                status=CriterionStatus.OK,
                algorithm_version="t",
                candidate_count=1,
            )
        },
        weights=dict(AggregationConfig().weights),
        transcript_available=True,
        fingerprint="fp",
        warnings=("test warning",),
    )


def test_html_escapes_user_content() -> None:
    html = render_video(_result(title=XSS))
    assert "<script>" not in html
    assert "&lt;script&gt;" in html


def test_html_shows_unavailable_criteria_and_warnings() -> None:
    html = render_video(_result())
    assert "unavailable" in html
    assert "test warning" in html


def test_all_formats_grouped_by_channel_and_episode(tmp_path: Path) -> None:
    r = _result()
    titles = {r.video.channel_id: "Meu Canal"}
    paths = ReportService(tmp_path).write([r], ["html", "json", "csv"], titles)
    cdir = tmp_path / f"meu-canal_{r.video.channel_id}"
    edir = cdir / "episodes" / episode_dirname(r.video)
    assert edir.name.endswith(f"_{r.video.id}") and edir.name[:4].isdigit()
    expected = {
        edir / "report.html",
        edir / "report.json",
        edir / "moments.csv",
        cdir / "moments.csv",
        cdir / "index.html",
        tmp_path / "index.html",
    }
    assert set(paths) == expected
    assert read_json(edir / "report.json") == r
    rows = list(csv.DictReader((edir / "moments.csv").open()))
    assert rows[0]["score_replay"] == ""  # unavailable != 0
    assert float(rows[0]["score_timestamps"]) == 0.9
    assert rows[0]["start"] == "01:34"  # snapped to the segment start (95 s) - 1 s padding
    index = (cdir / "index.html").read_text()
    assert f"episodes/{edir.name}/report.html" in index
    assert "Meu Canal" in (tmp_path / "index.html").read_text()


def test_channel_index_is_cumulative(tmp_path: Path) -> None:
    r1 = _result()
    r2 = r1.model_copy(update={"video": r1.video.model_copy(update={"id": "vid2"})})
    svc = ReportService(tmp_path)
    svc.write([r1], ["html", "csv"], {r1.video.channel_id: "Canal"})
    svc.write([r2], ["html", "csv"], {})  # another run, without the channel name
    cdirs = [d for d in tmp_path.iterdir() if d.is_dir()]
    assert len(cdirs) == 1  # reuses the channel's existing folder
    rows = list(csv.DictReader((cdirs[0] / "moments.csv").open()))
    assert {row["video_id"] for row in rows} == {"vid1", "vid2"}


def test_slugify() -> None:
    assert slugify("QUAL O MOMENTO MAIS ENGRAÇADO? (PT.5) | De Sola") == (
        "qual-o-momento-mais-engracado-pt-5-de-sola"
    )
    assert slugify("???") == "untitled"


def test_no_results_writes_nothing(tmp_path: Path) -> None:
    assert ReportService(tmp_path).write([], ["html", "csv"]) == []
