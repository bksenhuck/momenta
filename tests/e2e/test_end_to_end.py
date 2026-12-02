"""Full pipeline on controlled data: channel -> reports, plus the CLI over the result."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

import factories as f
from fakes import FakeGateway, FakeReplayProvider
from momenta.analysis.semantic import HashingEmbedder
from momenta.cli.commands import app
from momenta.core.models import Channel, Criterion
from momenta.infrastructure.settings import Settings
from momenta.pipeline import Pipeline, PipelineContext
from momenta.reporting import ReportService
from momenta.reporting.service import episode_dirname

AI_TALK = "inteligência artificial generativa vai substituir programadores modelos de linguagem"


def _transcript_vtt() -> str:
    lines = ["WEBVTT", ""]
    for i in range(120):  # 60 min in 30 s blocks
        start, end = i * 30, i * 30 + 30
        text = AI_TALK if 40 <= i < 44 else f"conversa geral bloco {i} sobre vários assuntos"
        lines += [
            f"{start // 3600:02d}:{start % 3600 // 60:02d}:{start % 60:02d}.000 --> "
            f"{end // 3600:02d}:{end % 3600 // 60:02d}:{end % 60:02d}.000",
            text,
            "",
        ]
    return "\n".join(lines)


def _comments(video_id: str):  # type: ignore[no-untyped-def]
    cs = [
        f.comment(f"21:0{i} que momento!", f"ts{i}", likes=10 + i, video_id=video_id)
        for i in range(6)
    ]
    cs += [
        f.comment(t, f"sem{i}", likes=2, video_id=video_id, replies=[("concordo demais", f"r{i}")])
        for i, t in enumerate(
            [
                "inteligência artificial vai substituir programadores mesmo",
                "essa parte da inteligência artificial generativa me assustou",
                "modelos de linguagem e inteligência artificial, que discussão",
                "programadores com medo da inteligência artificial generativa",
            ]
        )
    ]
    cs += [f.comment("melhor episódio!", f"g{i}", video_id=video_id) for i in range(3)]
    cs += [f.comment("1:59:59 fora da duração", "fora", video_id=video_id)]
    return f.collection(cs, video_id=video_id)


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> PipelineContext:
    data = tmp_path / "data"
    (data / "transcripts").mkdir(parents=True)
    (data / "transcripts" / "ep1.vtt").write_text(_transcript_vtt())
    cfg_path = tmp_path / "test.yaml"
    cfg_path.write_text(
        "semantic: {embedder: hashing, distance_threshold: 0.85,"
        " matching: {min_similarity: 0.2, min_margin: 0.05}}\n"
        "replay: {enabled: true}\n"
        "transcription: {providers: [file]}\n"
    )
    monkeypatch.setenv("MOMENTA_DATA_DIR", str(data))
    monkeypatch.setenv("MOMENTA_REPORTS_DIR", str(tmp_path / "reports"))
    monkeypatch.setenv("MOMENTA_CONFIG", str(cfg_path))
    videos = [
        f.video("ep1", duration=3600, channel_id="UC1"),
        f.video("ep2", duration=3000, channel_id="UC1"),
    ]
    replay = [0.1] * 100
    replay[35] = 1.0  # peak near 21:00
    from momenta.infrastructure.settings import load_config

    return PipelineContext(
        settings=Settings(),
        config=load_config(cfg_path),
        gateway_override=FakeGateway(
            Channel(id="UC1", title="Podcast Teste", uploads_playlist_id="UU1"),
            videos,
            {
                "ep1": _comments("ep1"),
                "ep2": f.collection([], video_id="ep2", comments_disabled=True),
            },
        ),
        embedder_override=HashingEmbedder(),
        replay_override=FakeReplayProvider({"ep1": replay}),
    )


def test_end_to_end(env: PipelineContext, tmp_path: Path) -> None:
    pipe = Pipeline(env)
    videos = pipe.discover_channel("UC1", limit=5)
    assert [v.id for v in videos] == ["ep1", "ep2"]

    results = []
    for v in videos:
        r, report = pipe.analyze_video(v)
        assert r is not None, report.failed
        results.append(r)
    ep1, ep2 = results

    # ep1: the timestamps moment (21:00) reinforced by replay; AI topic located
    top = ep1.moments[0]
    assert top.interval.start <= 1260 <= top.interval.end
    assert {Criterion.TIMESTAMPS, Criterion.ENGAGEMENT, Criterion.REPLAY} <= set(
        top.criteria_present
    )
    assert top.unique_authors >= 6
    ai = [m for m in ep1.moments if Criterion.SEMANTIC in m.criteria_present]
    assert ai and 1150 <= ai[0].interval.start <= 1350
    assert ai[0].transcript_excerpt and "inteligência" in ai[0].transcript_excerpt
    assert ep1.criteria[Criterion.TIMESTAMPS].diagnostics["out_of_range_timestamps"] == 1
    assert ep1.transcript_source == "file:vtt"

    # ep2: comments disabled, no transcript -> no moments, with warnings
    assert ep2.moments == ()
    assert any("disabled" in w for w in ep2.warnings)

    reports = tmp_path / "reports"
    out = ReportService(reports).write(results, ["html", "json", "csv"], {"UC1": "Podcast Teste"})
    cdir = reports / "podcast-teste_UC1"
    ep1_dir = cdir / "episodes" / episode_dirname(ep1.video)
    assert {ep1_dir / "report.html", cdir / "index.html", reports / "index.html"} <= set(out)
    html = (ep1_dir / "report.html").read_text()
    assert "Why it was selected" in html and "youtube.com/watch?v=ep1&amp;t=" in html
    assert "<svg" in html  # Most Replayed curve
    data = json.loads((ep1_dir / "report.json").read_text())
    assert data["moments"][0]["rank"] == 1
    rows = list(csv.DictReader((cdir / "moments.csv").open()))
    assert rows and rows[0]["video_id"] == "ep1" and rows[0]["score_timestamps"]

    # CLI over the persisted data (no network)
    runner = CliRunner()
    res = runner.invoke(app, ["status", "--channel-id", "UC1"])
    assert res.exit_code == 0, res.output
    assert "moments" in res.output
    res = runner.invoke(app, ["report", "--channel-id", "UC1", "-o", "json"])
    assert res.exit_code == 0, res.output
    res = runner.invoke(app, ["analyze-timestamps", "--video-id", "ep1"])
    assert res.exit_code == 0 and "timestamps" in res.output
    res = runner.invoke(app, ["aggregate", "--video-id", "https://youtu.be/ep1"])
    assert res.exit_code == 0, res.output
    res = runner.invoke(
        app, ["consolidate", "--channel-id", "UC1", "--target-minutes", "3", "--name", "best"]
    )
    assert res.exit_code == 0, res.output
    assert "Best moments across 2 episodes" in res.output
    compiled = json.loads((env.settings.reports_dir / "consolidated/best/report.json").read_text())
    assert compiled["moments"][0]["video_id"] == "ep1"  # ep2 has no moments
    assert compiled["selected_seconds"] <= 180

    labels = tmp_path / "labels.yaml"
    labels.write_text('videos:\n  ep1:\n    - {start: "21:00", end: "21:45"}\n')
    res = runner.invoke(app, ["evaluate", str(labels), "--k", "3"])
    assert res.exit_code == 0, res.output
    assert "configured" in res.output and "only timestamps" in res.output


def test_cli_without_api_key_fails_clearly(tmp_path: Path) -> None:
    res = CliRunner().invoke(app, ["analyze", "--channel-id", "UCx"])
    assert res.exit_code == 2
    assert "MOMENTA_YOUTUBE_API_KEY" in res.output


def test_cli_requires_target() -> None:
    res = CliRunner().invoke(app, ["analyze"])
    assert res.exit_code != 0
