"""Criterion 2 - semantic clustering of comments matched to the transcript.

Algorithm (``semantic-1.0``):

1. Preprocess (spam, short, duplicates; strip URLs/timestamps/mentions).
2. Comment embeddings ("query" role).
3. Clustering (cosine agglomerative by default); drop clusters with fewer than
   ``min_unique_authors`` distinct authors.
4. Label via c-TF-IDF + representative comments (closest to the centroid).
5. Match centroid -> transcript window (``TranscriptMatcher``), with a
   confidence derived from similarity, margin and member support.
6. Clusters without a reliable match do not become candidates - they go to
   ``diagnostics["unmatched_clusters"]`` (the spec forbids forcing a match).

``raw = unique_authors × confidence`` - collective interest weighted by how
certain the localization is. Likes/replies belong to the engagement criterion.

No LLM is used. Spot-checking ambiguous matches with an LLM is a possible
future extension (extension point: ``TranscriptMatcher``).
"""

from __future__ import annotations

import numpy as np

from momenta.analysis.common import CommentIndex
from momenta.analysis.semantic.clustering import centroid, cluster_embeddings, cluster_keywords
from momenta.analysis.semantic.config import SemanticConfig
from momenta.analysis.semantic.preprocessing import preprocess
from momenta.analysis.text_filters import TextFilter
from momenta.core.interfaces import Embedder
from momenta.core.models import (
    CandidateMoment,
    CommentCollection,
    Criterion,
    CriterionResult,
    CriterionStatus,
    SemanticCluster,
    Transcript,
    Video,
)
from momenta.core.scoring import normalize_scores
from momenta.matching import TranscriptMatcher

VERSION = "semantic-1.1"  # 1.1: filters meta/suggestion/navigation comments


class SemanticAnalyzer:
    criterion = Criterion.SEMANTIC
    version = VERSION

    def __init__(self, config: SemanticConfig, embedder: Embedder) -> None:
        self.config = config
        self.embedder = embedder

    def analyze(
        self,
        video: Video,
        collection: CommentCollection | None,
        transcript: Transcript | None,
    ) -> CriterionResult:
        cfg = self.config

        def not_ok(status: CriterionStatus, reason: str) -> CriterionResult:
            return CriterionResult.not_ok(video.id, self.criterion, status, VERSION, reason)

        if not cfg.enabled:
            return not_ok(CriterionStatus.DISABLED, "desabilitado")
        if collection is None or collection.comments_disabled:
            return not_ok(CriterionStatus.UNAVAILABLE, "no comments")
        if transcript is None or not transcript.segments:
            return not_ok(
                CriterionStatus.UNAVAILABLE,
                "no transcript: clusters cannot be located in time",
            )

        index = CommentIndex(collection)
        prep = preprocess(
            index,
            include_replies=cfg.include_replies,
            min_words=cfg.min_comment_words,
            max_comments=cfg.max_comments,
            exclude=TextFilter([*cfg.meta_patterns, *cfg.navigation_patterns]),
        )
        diagnostics: dict[str, object] = {
            "embedder": self.embedder.name,
            "comments_considered": len(prep.kept),
            "dropped_short": prep.dropped_short,
            "dropped_spam": prep.dropped_spam,
            "dropped_duplicates": prep.dropped_duplicates,
            "dropped_meta": prep.dropped_meta,
        }
        if len(prep.kept) < cfg.min_cluster_size:
            diagnostics["clusters"] = 0
            return CriterionResult(
                video_id=video.id,
                criterion=self.criterion,
                status=CriterionStatus.OK,
                algorithm_version=VERSION,
                diagnostics=diagnostics,
            )

        emb = self.embedder.embed([c.text for c in prep.kept], role="query")
        labels = cluster_embeddings(
            emb,
            algorithm=cfg.algorithm,
            distance_threshold=cfg.distance_threshold,
            min_cluster_size=cfg.min_cluster_size,
        )

        groups: list[np.ndarray] = []
        for lab in sorted(set(labels.tolist()) - {-1}):
            idx = np.flatnonzero(labels == lab)
            authors = {prep.kept[i].entry.author_id for i in idx}
            if len(authors) >= cfg.min_unique_authors:
                groups.append(idx)
        keywords = cluster_keywords(
            [" ".join(prep.kept[i].text for i in idx) for idx in groups], cfg.keyword_count
        )

        matcher = TranscriptMatcher(self.embedder, cfg.matching)
        matcher.index(transcript)

        matched: list[SemanticCluster] = []
        unmatched: list[dict[str, object]] = []
        for cid, (idx, kws) in enumerate(zip(groups, keywords, strict=True)):
            members = emb[idx]
            c = centroid(members)
            closest = idx[np.argsort(-(members @ c))][: cfg.representative_count]
            reps = tuple(prep.kept[i].entry.text[:280] for i in closest)
            authors = {prep.kept[i].entry.author_id for i in idx}
            outcome = matcher.match(c, members)
            cluster = SemanticCluster(
                cluster_id=cid,
                label=", ".join(kws[:3]) if kws else reps[0][:60],
                keywords=tuple(kws),
                representative_comments=reps,
                comment_ids=tuple(sorted(prep.kept[i].entry.id for i in idx)),
                size=len(idx),
                unique_authors=len(authors),
                best_similarity=round(outcome.best_similarity, 4),
                match=outcome.match,
            )
            if outcome.match is None:
                unmatched.append(
                    {
                        "label": cluster.label,
                        "size": cluster.size,
                        "unique_authors": cluster.unique_authors,
                        "best_similarity": cluster.best_similarity,
                        "reason": outcome.reason,
                        "examples": list(reps),
                    }
                )
            else:
                matched.append(cluster)

        raws = [c.unique_authors * (c.match.confidence if c.match else 0.0) for c in matched]
        scores = normalize_scores(raws, cfg.normalization)
        candidates = []
        for cluster, raw, score in zip(matched, raws, scores, strict=True):
            assert cluster.match is not None
            candidates.append(
                CandidateMoment(
                    video_id=video.id,
                    criterion=self.criterion,
                    interval=cluster.match.interval,
                    raw_score=round(raw, 6),
                    score=round(score, 6),
                    confidence=cluster.match.confidence,
                    evidence_count=cluster.size,
                    comment_ids=cluster.comment_ids,
                    justification=(
                        f"Topic '{cluster.label}' discussed by {cluster.unique_authors} authors "
                        f"({cluster.size} comments); matched to the transcript with "
                        f"similarity {cluster.match.similarity:.2f}, "
                        f"confidence {cluster.match.confidence:.2f}"
                    ),
                    algorithm_version=VERSION,
                    evidence=cluster,
                )
            )
        diagnostics.update(
            {
                "clusters": len(groups),
                "matched_clusters": len(matched),
                "unmatched_clusters": unmatched,
                "transcript_windows": len(matcher.windows),
            }
        )
        return CriterionResult(
            video_id=video.id,
            criterion=self.criterion,
            status=CriterionStatus.OK,
            algorithm_version=VERSION,
            candidates=tuple(sorted(candidates, key=lambda c: -c.score)),
            diagnostics=diagnostics,
        )
