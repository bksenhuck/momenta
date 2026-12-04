"""Contract tests: invariants every implementation of a port must satisfy."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import factories as f
from fakes import FakeReplayProvider, FakeTranscriptProvider
from momenta.aggregation import AggregationConfig, MomentRanker
from momenta.analysis.engagement import EngagementAnalyzer, EngagementConfig
from momenta.analysis.replay import ReplayAnalyzer, ReplayConfig
from momenta.analysis.semantic import HashingEmbedder, SemanticAnalyzer, SemanticConfig
from momenta.analysis.timestamps import TimestampAnalyzer, TimestampConfig
from momenta.core.interfaces import (
    Embedder,
    ReplayProvider,
    SpeechRecognition,
    TranscriptProvider,
)
from momenta.core.models import (
    AnalysisResult,
    CriterionResult,
    CriterionStatus,
    TranscriptSegment,
    Video,
)
from momenta.matching import MatchingConfig
from momenta.transcription.providers.file import FileTranscriptProvider
from momenta.transcription.providers.whisper import AudioFileTranscriptProvider

VIDEO = f.video(duration=2000)
TRANSCRIPT = f.transcript(
    [(i * 20.0, i * 20.0 + 20, f"fala {i} sobre tema {i % 5}") for i in range(100)]
)
COMMENTS = f.collection(
    [f.comment(f"12:{10 + i} tema {i % 5} muito bom mesmo", f"a{i}", likes=i) for i in range(12)]
    + [f.comment("fala sobre tema 3 excelente demais", f"b{i}") for i in range(4)]
)


# ======================================================================== analisadores


def _all_results() -> list[CriterionResult]:
    ts = TimestampAnalyzer(TimestampConfig()).analyze(VIDEO, COMMENTS)
    sem_cfg = SemanticConfig(
        embedder="hashing", matching=MatchingConfig(min_similarity=0.1, min_margin=0)
    )
    sem = SemanticAnalyzer(sem_cfg, HashingEmbedder()).analyze(VIDEO, COMMENTS, TRANSCRIPT)
    eng = EngagementAnalyzer(EngagementConfig()).analyze(
        VIDEO, COMMENTS, [*ts.candidates, *sem.candidates]
    )
    heat = FakeReplayProvider({VIDEO.id: [0.1] * 40 + [0.9, 1.0] + [0.1] * 58}).fetch_heatmap(VIDEO)
    rep = ReplayAnalyzer(ReplayConfig(enabled=True)).analyze(VIDEO, heat)
    return [ts, sem, eng, rep]


@pytest.mark.parametrize("result", _all_results(), ids=lambda r: r.criterion.value)
def test_analyzer_output_contract(result: CriterionResult) -> None:
    assert result.status is CriterionStatus.OK
    assert result.algorithm_version
    assert result.candidates, "the controlled scenario must produce candidates"
    for c in result.candidates:
        assert c.video_id == VIDEO.id
        assert c.criterion is result.criterion
        assert 0 <= c.score <= 1 and 0 <= c.confidence <= 1
        assert 0 <= c.interval.start <= c.interval.end <= VIDEO.duration_seconds
        assert c.justification and c.algorithm_version == result.algorithm_version
        assert c.evidence_count >= 1
        assert c.evidence.kind in ("timestamps", "semantic", "engagement", "replay")
    # stable serialization (persistence/reports)
    again = CriterionResult.model_validate(json.loads(result.model_dump_json()))
    assert again == result


def test_analyzers_accept_empty_inputs() -> None:
    empty = f.collection([])
    outs = [
        TimestampAnalyzer(TimestampConfig()).analyze(VIDEO, empty),
        SemanticAnalyzer(SemanticConfig(embedder="hashing"), HashingEmbedder()).analyze(
            VIDEO, empty, TRANSCRIPT
        ),
        EngagementAnalyzer(EngagementConfig()).analyze(VIDEO, empty, []),
    ]
    assert all(o.status is CriterionStatus.OK and o.candidates == () for o in outs)


def test_models_are_immutable() -> None:
    res = _all_results()[0]
    with pytest.raises(Exception):  # noqa: B017 - pydantic ValidationError (frozen)
        res.candidates[0].score = 0.0  # type: ignore[misc]
    assert isinstance(res.candidates, tuple)


def test_aggregation_consumes_only_contract() -> None:
    moments = MomentRanker(AggregationConfig()).rank(VIDEO, _all_results(), TRANSCRIPT, COMMENTS)
    assert moments and [m.rank for m in moments] == list(range(1, len(moments) + 1))
    for m in moments:
        assert set(m.effective_weights) <= set(m.criterion_scores)
        assert abs(sum(m.effective_weights.values()) - 1) < 1e-6


def test_analysis_result_json_roundtrip() -> None:
    from datetime import UTC, datetime

    results = _all_results()
    moments = MomentRanker(AggregationConfig()).rank(VIDEO, results, TRANSCRIPT, COMMENTS)
    ar = AnalysisResult(
        video=VIDEO,
        generated_at=datetime.now(UTC),
        moments=tuple(moments),
        criteria={},
        weights={},
        transcript_available=True,
        fingerprint="x",
    )
    assert AnalysisResult.model_validate_json(ar.model_dump_json()) == ar


# ======================================================================== transcript providers


class _FakeSTT:
    name = "fake-stt"

    def transcribe(self, audio_path: Path, language: str | None = None) -> SpeechRecognition:
        segments = [
            TranscriptSegment(start=1, end=2, text="b"),
            TranscriptSegment(start=0, end=1, text="a"),
        ]
        return SpeechRecognition(segments, "pt")


def _transcript_providers(tmp: Path) -> list[tuple[TranscriptProvider, Video, Video]]:
    """(provider, video with data, video without data)."""
    tdir, adir = tmp / "t", tmp / "a"
    tdir.mkdir()
    adir.mkdir()
    (tdir / "has.vtt").write_text("WEBVTT\n\n00:00:00.000 --> 00:00:02.000\noi\n")
    (adir / "has.wav").write_bytes(b"")
    has, missing = f.video("has"), f.video("missing")
    return [
        (FileTranscriptProvider(tdir), has, missing),
        (AudioFileTranscriptProvider(adir, _FakeSTT()), has, missing),
        (
            FakeTranscriptProvider({"has": f.transcript([(0, 1, "x")], video_id="has")}),
            has,
            missing,
        ),
    ]


def test_transcript_provider_contract(tmp_path: Path) -> None:
    for provider, has, missing in _transcript_providers(tmp_path):
        assert isinstance(provider, TranscriptProvider)
        assert provider.name
        assert provider.fetch(missing) is None, provider.name
        t = provider.fetch(has)
        assert t is not None and t.video_id == has.id and t.segments, provider.name
        assert [s.start for s in t.segments] == sorted(s.start for s in t.segments)


@pytest.mark.network
def test_youtube_captions_provider_contract() -> None:
    from momenta.transcription.providers.youtube_captions import YouTubeCaptionsProvider

    p = YouTubeCaptionsProvider(["pt", "en"])
    t = p.fetch(f.video("Tq5ctdXE3EQ", duration=3372))
    assert t is not None and t.segments and t.video_id == "Tq5ctdXE3EQ"


# ======================================================================== embedders


def _embedders() -> list[Embedder]:
    return [HashingEmbedder()]


@pytest.mark.parametrize("embedder", _embedders(), ids=lambda e: e.name)
def test_embedder_contract(embedder: Embedder) -> None:
    _check_embedder(embedder)


@pytest.mark.slow
def test_sentence_transformer_contract() -> None:
    from momenta.analysis.semantic import SentenceTransformerEmbedder

    _check_embedder(SentenceTransformerEmbedder(SemanticConfig().model))


def _check_embedder(embedder: Embedder) -> None:
    assert isinstance(embedder, Embedder)
    texts = ["inteligência artificial", "receita de bolo", "inteligência artificial"]
    v = embedder.embed(texts)
    assert v.shape[0] == 3 and v.dtype == np.float32
    assert np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-4)
    assert np.allclose(v[0], v[2], atol=1e-5)  # deterministic
    assert float(v[0] @ v[2]) > float(v[0] @ v[1])
    assert embedder.embed(texts, role="passage").shape == v.shape


# ======================================================================== replay


@pytest.mark.parametrize("provider", [FakeReplayProvider({"vid1": [0.5] * 100})], ids=["fake"])
def test_replay_provider_contract(provider: ReplayProvider) -> None:
    assert isinstance(provider, ReplayProvider)
    hm = provider.fetch_heatmap(f.video("vid1"))
    assert hm is not None and all(0 <= p.intensity <= 1 for p in hm.points)
    assert provider.fetch_heatmap(f.video("other")) is None


@pytest.mark.network
def test_ytdlp_replay_provider_contract() -> None:
    from momenta.analysis.replay.provider import YtDlpReplayProvider

    hm = YtDlpReplayProvider().fetch_heatmap(f.video("Tq5ctdXE3EQ", duration=3372))
    assert hm is not None and len(hm.points) > 10
    assert max(p.intensity for p in hm.points) == pytest.approx(1.0)
