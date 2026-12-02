"""Criteria combination and final ranking of moments."""

from __future__ import annotations

import re

from momenta.aggregation.config import AggregationConfig
from momenta.aggregation.consolidation import Consolidator, MomentGroup, TopicSimilarity
from momenta.analysis.common import CommentIndex, format_seconds
from momenta.analysis.semantic.preprocessing import clean_text
from momenta.analysis.text_filters import (
    TextFilter,
    default_meta_patterns,
    default_navigation_patterns,
)
from momenta.analysis.timestamps.parser import parse_timestamps
from momenta.core.models import (
    CandidateMoment,
    CommentCollection,
    Criterion,
    CriterionResult,
    FinalMoment,
    ReplayEvidence,
    SemanticCluster,
    TimeInterval,
    Transcript,
    Video,
)
from momenta.core.scoring import combine_scores

LABELS = {
    Criterion.TIMESTAMPS: "Timestamps",
    Criterion.SEMANTIC: "Semantic",
    Criterion.ENGAGEMENT: "Engagement",
    Criterion.REPLAY: "Most Replayed",
}
EXCERPT_CHARS = 700
EXCERPT_LEAD_SECONDS = 5.0  # context before the highlighted point
TITLE_MAX_CHARS = 90
TITLE_MIN_WORDS = 3
TITLE_MAX_TIMESTAMPS = 2  # more distinct timestamps = an index of the episode
TITLE_TS_TOLERANCE = 30.0
_TITLE_EXCLUDE = TextFilter([*default_meta_patterns(), *default_navigation_patterns()])


class MomentRanker:
    def __init__(self, config: AggregationConfig) -> None:
        self.config = config

    def rank(
        self,
        video: Video,
        results: list[CriterionResult],
        transcript: Transcript | None = None,
        comments: CommentCollection | None = None,
        topic_similarity: TopicSimilarity | None = None,
    ) -> list[FinalMoment]:
        cfg = self.config
        available = {r.criterion for r in results if r.available}
        candidates = [c for r in results if r.available for c in r.candidates]
        consolidator = Consolidator(cfg, transcript, topic_similarity)
        groups = consolidator.group(candidates)
        index = CommentIndex(comments) if comments else None

        scored: list[tuple[float, MomentGroup, FinalMoment]] = []
        for g in groups:
            per: dict[Criterion, float | None] = {}
            for crit in Criterion:
                if crit not in available:
                    per[crit] = None
                else:
                    per[crit] = max(
                        (m.score for m in g.members if m.criterion is crit), default=0.0
                    )
            final, eff = combine_scores(per, cfg.weights)
            if final < cfg.min_final_score:
                continue
            interval = consolidator.final_interval(g, float(video.duration_seconds))
            excerpt_start = min(
                max(interval.start, g.anchor_second() - EXCERPT_LEAD_SECONDS), interval.end
            )
            excerpt = (
                transcript.text_between(excerpt_start, interval.end)[:EXCERPT_CHARS]
                if transcript
                else None
            ) or None
            moment = FinalMoment(
                rank=1,  # set after sorting
                video_id=video.id,
                interval=interval,
                title=self._title(g, index, excerpt, interval),
                url=video.url_at(interval.start),
                final_score=round(final, 6),
                criterion_scores={
                    k: (round(v, 6) if v is not None else None) for k, v in per.items()
                },
                effective_weights={k: round(v, 6) for k, v in eff.items()},
                criteria_present=tuple(
                    c for c in Criterion if any(m.criterion is c for m in g.members)
                ),
                transcript_excerpt=excerpt,
                justification=self._justify(g, per, eff),
                sources=tuple(g.members),
                semantic_confidence=max(
                    (m.confidence for m in g.members if m.criterion is Criterion.SEMANTIC),
                    default=None,
                ),
                replay_intensity=max(
                    (
                        m.evidence.peak_intensity
                        for m in g.members
                        if isinstance(m.evidence, ReplayEvidence)
                    ),
                    default=None,
                ),
                **self._comment_stats(g, index),
            )
            scored.append((final, g, moment))

        scored.sort(key=lambda t: (-t[0], -len(t[2].criteria_present), t[2].interval.start))
        return [
            m.model_copy(update={"rank": i + 1}) for i, (_, _, m) in enumerate(scored[: cfg.top_k])
        ]

    @staticmethod
    def _comment_stats(g: MomentGroup, index: CommentIndex | None) -> dict[str, int]:
        ids = {cid for m in g.members for cid in m.comment_ids}
        if index is None or not ids:
            return {
                "comment_count": len(ids),
                "unique_authors": 0,
                "total_likes": 0,
                "total_replies": 0,
            }
        entries = [e for cid in ids if (e := index.get(cid))]
        return {
            "comment_count": len(entries),
            "unique_authors": len({e.author_id for e in entries}),
            "total_likes": sum(e.like_count for e in entries),
            "total_replies": sum(e.reply_count for e in entries),
        }

    @staticmethod
    def _title(
        g: MomentGroup, index: CommentIndex | None, excerpt: str | None, interval: TimeInterval
    ) -> str:
        """Most-liked comment of the moment (the audience describes it better than keywords).

        Skips navigation/suggestion comments, episode indexes (many timestamps) and those
        that, once timestamps and repeated
        emojis are stripped, become too short ("10:05 kkkkk"). Fallbacks: the semantic
        cluster label, the start of the transcript excerpt.
        """
        if index is not None:
            ids = {cid for m in g.members for cid in m.comment_ids}
            entries = sorted(
                (e for cid in ids if (e := index.get(cid))), key=lambda e: (-e.like_count, e.id)
            )
            for e in entries:
                if _TITLE_EXCLUDE.matches(e.text):
                    continue
                cited = [t.seconds for t in parse_timestamps(e.text) if t.seconds is not None]
                if len(set(cited)) > TITLE_MAX_TIMESTAMPS:
                    continue  # an index of the episode ("0:31 A - 5:12 B - ..."), not a title
                if cited and not any(
                    interval.start - TITLE_TS_TOLERANCE <= t <= interval.end + TITLE_TS_TOLERANCE
                    for t in cited
                ):
                    continue  # comment about another part of the video
                text = re.sub(r"[(\[]\s*[)\]]", " ", clean_text(e.text))  # "( )" left by timestamps
                text = re.sub(r"\s+", " ", text).strip(" -–—:,.;")
                if len(re.findall(r"[^\W\d_]{2,}", text)) < TITLE_MIN_WORDS:
                    continue
                text = text[0].upper() + text[1:]
                if len(text) > TITLE_MAX_CHARS:
                    text = text[:TITLE_MAX_CHARS].rsplit(" ", 1)[0] + "…"
                return f"“{text}”"
        semantic = [m for m in g.members if isinstance(m.evidence, SemanticCluster)]
        if semantic:
            best = max(semantic, key=lambda m: m.score)
            assert isinstance(best.evidence, SemanticCluster)
            return best.evidence.label.capitalize()
        if excerpt:
            words = re.sub(r"\s+", " ", excerpt).split(" ")
            return " ".join(words[:12]) + ("…" if len(words) > 12 else "")
        return f"Moment at {format_seconds(interval.start)}"

    @staticmethod
    def _justify(
        g: MomentGroup, per: dict[Criterion, float | None], eff: dict[Criterion, float]
    ) -> str:
        parts: list[str] = []
        by_crit: dict[Criterion, CandidateMoment] = {}
        for m in g.members:
            if m.criterion not in by_crit or m.score > by_crit[m.criterion].score:
                by_crit[m.criterion] = m
        for crit in Criterion:
            score = per.get(crit)
            if score is None:
                continue
            if crit in by_crit:
                parts.append(
                    f"{LABELS[crit]} {score:.2f} (weight {eff.get(crit, 0):.0%}): "
                    f"{by_crit[crit].justification}"
                )
        missing = [LABELS[c] for c, s in per.items() if s is None]
        if missing:
            parts.append("Unavailable (weights redistributed): " + ", ".join(missing))
        return " | ".join(parts)
