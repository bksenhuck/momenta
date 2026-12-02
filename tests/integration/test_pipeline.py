"""Pipeline with test doubles (no network, no models): caching, reprocessing, failures."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

import factories as f
from fakes import FakeGateway, FakeReplayProvider, FakeTranscriptProvider
from momenta.analysis.semantic import HashingEmbedder
from momenta.core.exceptions import QuotaExceededError
from momenta.core.models import Channel, Criterion, CriterionStatus, Playlist
from momenta.extraction import STEP_NAMES
from momenta.infrastructure.settings import AppConfig, Settings
from momenta.pipeline import Pipeline, PipelineContext, RunOptions
from momenta.transcription.service import TranscriptionService

TRANSCRIPT = f.transcript(
    [(i * 30.0, i * 30.0 + 30, f"trecho {i} sobre assunto {i // 4}") for i in range(40)]
)


def comments():  # type: ignore[no-untyped-def]
    return f.collection(
        [
            f.comment("12:45 sensacional", "a", likes=20, replies=[("verdade", "x")]),
            f.comment("12:50 morri", "b", likes=3),
            f.comment("13:00 que isso", "c"),
            f.comment("aos 5:00 também", "d"),
        ]
    )


@pytest.fixture
def ctx(tmp_path: Path) -> PipelineContext:
    cfg = AppConfig.model_validate(
        {"semantic": {"embedder": "hashing"}, "replay": {"enabled": True}}
    )
    gw = FakeGateway(
        Channel(id="UC1", title="Canal", uploads_playlist_id="UU1"),
        [f.video("vid1", duration=1200, channel_id="UC1")],
        {"vid1": comments()},
        {"PL1": (Playlist(id="PL1", title="Best of", channel_id="UC1"), ["vid1", "gone"])},
    )
    return PipelineContext(
        settings=Settings(data_dir=tmp_path, reports_dir=tmp_path / "reports"),
        config=cfg,
        gateway_override=gw,
        embedder_override=HashingEmbedder(),
        replay_override=FakeReplayProvider({"vid1": [0.1] * 25 + [1.0] + [0.1] * 74}),
        transcription_override=TranscriptionService([FakeTranscriptProvider({"vid1": TRANSCRIPT})]),
    )


def stages(ctx: PipelineContext) -> dict[str, str]:
    return {r.stage: r.status for r in ctx.repo.latest_runs(["vid1"])}


def test_full_run_then_everything_cached(ctx: PipelineContext) -> None:
    pipe = Pipeline(ctx)
    video = pipe.discover_channel("UC1", 5)[0]
    result, report = pipe.analyze_video(video)
    assert result is not None and not report.failed
    assert result.moments, "should find at least one moment"
    assert result.moments[0].interval.start <= 770 <= result.moments[0].interval.end
    assert result.criteria[Criterion.REPLAY].status is CriterionStatus.OK
    first = stages(ctx)
    assert first["moments"] == "done"
    assert set(first) == set(STEP_NAMES)
    files = sorted(p.stem for p in ctx.store.video_dir("vid1").iterdir())
    assert files == sorted(STEP_NAMES)  # every step saved its result

    gw = ctx.gateway
    calls_before = len(gw.calls)  # type: ignore[attr-defined]
    result2, _ = Pipeline(ctx).analyze_video(video)
    second = stages(ctx)
    assert all(s == "skipped" for s in second.values()), second
    assert len(gw.calls) == calls_before  # type: ignore[attr-defined]  # no new API calls
    assert result2 is not None and result2.fingerprint == result.fingerprint


def test_weight_change_only_reruns_aggregation(ctx: PipelineContext) -> None:
    video = Pipeline(ctx).discover_channel("UC1", 5)[0]
    Pipeline(ctx).analyze_video(video)
    new_cfg = ctx.config.model_copy(deep=True)
    new_cfg.aggregation.weights[Criterion.REPLAY] = 0.9
    ctx2 = PipelineContext(
        settings=ctx.settings,
        config=new_cfg,
        gateway_override=ctx.gateway_override,
        embedder_override=ctx.embedder_override,
        replay_override=ctx.replay_override,
        transcription_override=ctx.transcription_override,
    )
    Pipeline(ctx2).analyze_video(video)
    st = stages(ctx2)
    assert st["moments"] == "done"
    assert {k: v for k, v in st.items() if k != "moments"} == {
        k: "skipped" for k in st if k != "moments"
    }


def test_algorithm_param_change_reruns_affected_stages(ctx: PipelineContext) -> None:
    video = Pipeline(ctx).discover_channel("UC1", 5)[0]
    Pipeline(ctx).analyze_video(video)
    new_cfg = ctx.config.model_copy(deep=True)
    new_cfg.timestamps.window_seconds = 10
    ctx2 = PipelineContext(
        settings=ctx.settings,
        config=new_cfg,
        gateway_override=ctx.gateway_override,
        embedder_override=ctx.embedder_override,
        replay_override=ctx.replay_override,
        transcription_override=ctx.transcription_override,
    )
    Pipeline(ctx2).analyze_video(video)
    st = stages(ctx2)
    assert st["timestamps"] == "done"
    assert st["semantic"] == "skipped"
    assert st["replay"] == "skipped"
    assert st["comments"] == "skipped"
    assert st["transcript"] == "skipped"


def test_transcript_missing_degrades_gracefully(ctx: PipelineContext) -> None:
    ctx.transcription_override = TranscriptionService([FakeTranscriptProvider({})])
    pipe = Pipeline(ctx)
    video = pipe.discover_channel("UC1", 5)[0]
    result, _ = pipe.analyze_video(video)
    assert result is not None
    assert result.criteria[Criterion.SEMANTIC].status is CriterionStatus.UNAVAILABLE
    assert not result.transcript_available
    assert result.warnings
    m = result.moments[0]
    assert m.criterion_scores[Criterion.SEMANTIC] is None
    assert Criterion.SEMANTIC not in m.effective_weights


def test_analyzer_failure_is_isolated(
    ctx: PipelineContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    pipe = Pipeline(ctx)
    video = pipe.discover_channel("UC1", 5)[0]

    def boom(*a: object, **k: object) -> None:
        raise RuntimeError("replay bug")

    monkeypatch.setattr(pipe.extractor.step("replay"), "compute", boom)
    result, report = pipe.analyze_video(video)
    assert result is not None
    assert result.criteria[Criterion.REPLAY].status is CriterionStatus.FAILED
    assert "replay" in report.failed
    assert stages(ctx)["replay"] == "failed"
    assert not ctx.store.path("vid1", "replay").exists()  # failures are not cached
    monkeypatch.undo()
    result2, _ = Pipeline(ctx).analyze_video(video)
    assert result2 is not None and result2.criteria[Criterion.REPLAY].status is CriterionStatus.OK


def test_quota_exhaustion_uses_cache_and_continues(ctx: PipelineContext) -> None:
    pipe = Pipeline(ctx)
    video = pipe.discover_channel("UC1", 5)[0]

    def no_quota(*a: object, **k: object) -> None:
        raise QuotaExceededError("no quota")

    ctx.gateway.get_comments = no_quota  # type: ignore[method-assign]
    result, _ = pipe.analyze_video(video)
    assert result is not None
    assert result.criteria[Criterion.TIMESTAMPS].status is CriterionStatus.UNAVAILABLE
    assert result.warnings


def test_skip_heatmap_option(ctx: PipelineContext) -> None:
    ctx.options = RunOptions(heatmap=False)
    pipe = Pipeline(ctx)
    video = pipe.discover_channel("UC1", 5)[0]
    result, _ = pipe.analyze_video(video)
    assert result is not None
    assert result.criteria[Criterion.REPLAY].status is CriterionStatus.DISABLED
    assert ctx.replay_override.calls == 0  # type: ignore[union-attr]


def test_cached_transcript_not_regenerated(ctx: PipelineContext) -> None:
    provider = FakeTranscriptProvider({"vid1": TRANSCRIPT})
    ctx.transcription_override = TranscriptionService([provider])
    pipe = Pipeline(ctx)
    video = pipe.discover_channel("UC1", 5)[0]
    pipe.analyze_video(video, until="transcript")
    pipe.analyze_video(video, until="transcript")
    assert provider.calls == 1
    assert ctx.gateway.calls.count("comments:vid1") == 0  # type: ignore[attr-defined]


def test_external_data_fetched_only_once(ctx: PipelineContext) -> None:
    """Episodes, comments and Most Replayed come from local storage after the first fetch."""
    pipe = Pipeline(ctx)
    video = pipe.discover_channel("UC1", 5)[0]  # the channel has a single episode
    pipe.analyze_video(video)
    gw, replay = ctx.gateway, ctx.replay_provider
    calls, replay_calls = list(gw.calls), replay.calls  # type: ignore[attr-defined]

    ctx.options = RunOptions(force=True)  # --force recomputes analyses, never refetches
    again = Pipeline(ctx)
    assert again.discover_channel("UC1", 5) == [video]
    again.analyze_video(video)
    assert gw.calls == calls  # type: ignore[attr-defined]
    assert replay.calls == replay_calls  # type: ignore[attr-defined]

    ctx.options = RunOptions(refresh_comments=True)  # --refresh fetches again
    Pipeline(ctx).discover_channel("UC1", 5)
    assert len(gw.calls) > len(calls)  # type: ignore[attr-defined]


def test_offline_analysis_never_fetches(ctx: PipelineContext) -> None:
    """Single-criterion commands only read saved files."""
    pipe = Pipeline(ctx)
    video = pipe.discover_channel("UC1", 5)[0]
    result = pipe.run_until(video, "timestamps", offline=True)
    assert ctx.gateway.calls.count("comments:vid1") == 0  # type: ignore[attr-defined]
    assert result is not None and result.status is CriterionStatus.UNAVAILABLE  # type: ignore[attr-defined]


def test_step_dependencies(ctx: PipelineContext) -> None:
    deps = Pipeline(ctx).extractor.dependencies
    assert deps("transcript") == {"metadata", "transcript"}
    assert deps("replay") == {"metadata", "heatmap", "replay"}
    assert deps("engagement") == {
        "metadata",
        "comments",
        "transcript",
        "timestamps",
        "semantic",
        "engagement",
    }
    assert deps("moments") == set(STEP_NAMES)


def test_missing_heatmap_is_fetched_again_later(ctx: PipelineContext) -> None:
    """New videos have no Most Replayed yet; a saved "no curve" answer expires."""
    provider = FakeReplayProvider({})  # no curve for any video
    ctx.replay_override = provider
    pipe = Pipeline(ctx)
    video = pipe.discover_channel("UC1", 5)[0]
    pipe.analyze_video(video)
    pipe.analyze_video(video)
    assert provider.calls == 1  # still fresh: read from the saved file

    path = ctx.store.path("vid1", "heatmap")
    saved = json.loads(path.read_text())
    saved["saved_at"] = (datetime.now(UTC) - timedelta(hours=25)).isoformat()
    path.write_text(json.dumps(saved))
    Pipeline(ctx).analyze_video(video)
    assert provider.calls == 2


def test_saved_heatmap_curve_never_expires(ctx: PipelineContext) -> None:
    pipe = Pipeline(ctx)
    video = pipe.discover_channel("UC1", 5)[0]
    pipe.analyze_video(video)
    path = ctx.store.path("vid1", "heatmap")
    saved = json.loads(path.read_text())
    saved["saved_at"] = (datetime.now(UTC) - timedelta(days=30)).isoformat()
    path.write_text(json.dumps(saved))
    Pipeline(ctx).analyze_video(video)
    assert ctx.replay_provider.calls == 1  # type: ignore[attr-defined]


def test_playlist_discovery_saves_and_analyzes_its_episodes(ctx: PipelineContext) -> None:
    pipe = Pipeline(ctx)
    playlist, videos = pipe.discover_playlist("PL1")
    assert playlist.title == "Best of"
    assert [v.id for v in videos] == ["vid1"]  # "gone" is not available
    assert ctx.repo.get_video("vid1") is not None
    result, _ = pipe.analyze_video(videos[0])
    assert result is not None and result.moments
