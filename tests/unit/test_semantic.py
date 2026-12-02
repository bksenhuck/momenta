from __future__ import annotations

import numpy as np

import factories as f
from momenta.analysis.common import CommentIndex
from momenta.analysis.semantic import HashingEmbedder, SemanticAnalyzer, SemanticConfig
from momenta.analysis.semantic.clustering import cluster_embeddings, cluster_keywords
from momenta.analysis.semantic.preprocessing import clean_text, looks_like_spam, preprocess
from momenta.core.models import CriterionStatus, SemanticCluster
from momenta.matching import MatchingConfig, TranscriptMatcher, build_windows

TRANSCRIPT = f.transcript(
    [
        (0, 30, "bom dia pessoal bem vindos ao programa de hoje"),
        (30, 60, "vamos falar sobre muitas coisas interessantes hoje"),
        (600, 630, "inteligência artificial generativa vai substituir programadores"),
        (630, 660, "modelos de linguagem escrevem código inteligência artificial"),
        (1200, 1230, "reserva de emergência antes de investir tesouro selic"),
        (1230, 1260, "investir com juros compostos reserva emergência"),
        (1800, 1830, "receita de bolo de cenoura com cobertura de chocolate"),
    ]
)

AI = [
    "inteligência artificial vai substituir programadores mesmo",
    "essa parte da inteligência artificial generativa me assustou",
    "modelos de linguagem escrevendo código, inteligência artificial impressiona",
    "programadores com medo da inteligência artificial generativa",
]
MONEY = [
    "reserva de emergência antes de investir, conselho de ouro",
    "tesouro selic como reserva de emergência faz sentido",
    "investir sem reserva de emergência foi meu erro",
]
GENERIC = [
    "melhor episódio do ano!",
    "parabéns pelo trabalho de vocês",
    "traz ele de novo por favor",
]


def config(**kw: object) -> SemanticConfig:
    base: dict[str, object] = {
        "embedder": "hashing",
        "distance_threshold": 0.85,
        "min_cluster_size": 3,
        "min_unique_authors": 3,
        "matching": MatchingConfig(
            min_similarity=0.2, min_margin=0.05, window_seconds=30, stride_seconds=30
        ),
    }
    base.update(kw)
    return SemanticConfig.model_validate(base)


def comments() -> list:  # type: ignore[type-arg]
    return [f.comment(t, f"u{i}") for i, t in enumerate(AI + MONEY + GENERIC)]


def test_preprocessing_removes_spam_short_and_duplicates() -> None:
    cs = [
        f.comment("ótimo", "a"),
        f.comment("Ganhe dinheiro agora https://x.y https://z.w", "b"),
        f.comment("A discussão sobre economia foi excelente", "c"),
        f.comment("a discussão sobre ECONOMIA foi excelente!!", "d"),
        f.comment("kkkkkkkkk", "e"),
    ]
    rep = preprocess(
        CommentIndex(f.collection(cs)), include_replies=True, min_words=3, max_comments=100
    )
    assert len(rep.kept) == 1
    assert rep.dropped_spam == 1
    assert rep.dropped_duplicates == 1
    assert rep.dropped_short == 2


def test_clean_text_strips_noise() -> None:
    assert clean_text("12:45 olha isso https://a.b @fulano kkkkkkk") == "olha isso kk"
    assert looks_like_spam("chama no whatsapp")
    assert not looks_like_spam("ótima conversa sobre ciência")


def test_cluster_embeddings_marks_small_clusters_as_noise() -> None:
    emb = HashingEmbedder().embed(AI + MONEY + GENERIC)
    labels = cluster_embeddings(
        emb, algorithm="agglomerative", distance_threshold=0.85, min_cluster_size=3
    )
    ai_labels = set(labels[: len(AI)].tolist())
    assert len(ai_labels) == 1 and -1 not in ai_labels
    assert labels[len(AI)] != labels[0]


def test_cluster_embeddings_small_input() -> None:
    assert (
        cluster_embeddings(
            np.zeros((2, 4), np.float32),
            algorithm="agglomerative",
            distance_threshold=0.5,
            min_cluster_size=3,
        )
        == -1
    ).all()


def test_keywords_are_distinctive() -> None:
    kws = cluster_keywords([" ".join(AI), " ".join(MONEY)], top_k=3)
    assert any("inteligência" in k or "artificial" in k for k in kws[0])
    assert any("reserva" in k or "emergência" in k for k in kws[1])


def test_windows_preserve_time() -> None:
    windows = build_windows(TRANSCRIPT, window_seconds=45, stride_seconds=15)
    assert windows[0].start == 0 and windows[0].end >= 45
    assert all(w.end > w.start for w in windows)
    assert [w.start for w in windows] == sorted(w.start for w in windows)


def test_matcher_rejects_low_similarity() -> None:
    emb = HashingEmbedder()
    m = TranscriptMatcher(emb, MatchingConfig(min_similarity=0.99))
    m.index(TRANSCRIPT)
    v = emb.embed(["completamente diferente nada a ver"])
    out = m.match(v[0], v)
    assert out.match is None and out.reason


def test_semantic_links_clusters_to_transcript() -> None:
    video = f.video(duration=2000)
    res = SemanticAnalyzer(config(), HashingEmbedder()).analyze(
        video, f.collection(comments()), TRANSCRIPT
    )
    assert res.status is CriterionStatus.OK
    intervals = {
        c.evidence.label: (c.interval.start, c.interval.end)  # type: ignore[union-attr]
        for c in res.candidates
    }
    assert any(s >= 600 and e <= 690 for s, e in intervals.values())
    assert any(s >= 1200 and e <= 1290 for s, e in intervals.values())
    for c in res.candidates:
        assert isinstance(c.evidence, SemanticCluster)
        assert c.evidence.match is not None
        assert 0 < c.confidence <= 1
        assert c.evidence.unique_authors >= 3


def test_semantic_requires_distinct_authors() -> None:
    cs = [f.comment(t, "mesmo-autor") for t in AI]
    res = SemanticAnalyzer(config(), HashingEmbedder()).analyze(
        f.video(), f.collection(cs), TRANSCRIPT
    )
    assert res.candidates == ()


def test_semantic_without_transcript_is_unavailable() -> None:
    res = SemanticAnalyzer(config(), HashingEmbedder()).analyze(
        f.video(), f.collection(comments()), None
    )
    assert res.status is CriterionStatus.UNAVAILABLE
    assert "transcript" in (res.reason or "")


def test_semantic_records_unmatched_clusters() -> None:
    cfg = config(matching=MatchingConfig(min_similarity=0.95))
    res = SemanticAnalyzer(cfg, HashingEmbedder()).analyze(
        f.video(), f.collection(comments()), TRANSCRIPT
    )
    assert res.candidates == ()
    assert res.diagnostics["unmatched_clusters"]
