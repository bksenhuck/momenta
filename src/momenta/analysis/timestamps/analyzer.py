"""Criterion 1 - explicit timestamps in comments.

Algorithm (version ``timestamps-1.0``):

1. Extract timestamps from comments and replies; drop invalid ones and those
   beyond the video duration (counted in ``diagnostics``).
2. Remove repetitions of the same timestamp within a comment and duplicated
   comments (same author + same text).
3. Index comments (> ``index_comment_threshold`` distinct timestamps) weigh each
   mention ``1/n`` - a chapter list is not collective interest.
4. Group sorted mentions into regions by chaining within a window of
   ``window_seconds``, limitado a ``max_region_span_seconds``.
5. Per region, each author counts at most once (with their highest weight):
   ``raw = weighted_authors + α·log1p(likes_dedup) + β·log1p(replies)``
   where ``likes_dedup`` sums, per author, only their most-liked comment.
6. Confidence = ``1 - exp(-weighted_authors / 2)`` (1 author ≈ 0.39; 5 ≈ 0.92).

Version 1.1:
* navigation comments ("o programa começa aos 10:08", "pula pra …") are
  dropped (``navigation_patterns``; counted in ``diagnostics``);
* the interval is anchored on the most cited timestamp (``anchor_before_seconds`` /
  ``anchor_after_seconds``) instead of covering the whole region.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass

from momenta.analysis.common import CommentIndex, format_seconds
from momenta.analysis.text_filters import TextFilter
from momenta.analysis.timestamps.config import TimestampConfig
from momenta.analysis.timestamps.parser import parse_timestamps
from momenta.core.models import (
    CandidateMoment,
    CommentCollection,
    Criterion,
    CriterionResult,
    CriterionStatus,
    TimeInterval,
    TimestampEvidence,
    TimestampMention,
    Video,
)
from momenta.core.scoring import normalize_scores

VERSION = "timestamps-1.1"


@dataclass(frozen=True, slots=True)
class _Region:
    mentions: tuple[TimestampMention, ...]


class TimestampAnalyzer:
    criterion = Criterion.TIMESTAMPS
    version = VERSION

    def __init__(self, config: TimestampConfig) -> None:
        self.config = config
        self.navigation = TextFilter(config.navigation_patterns)

    # ------------------------------------------------------------------ extraction

    def extract_mentions(
        self, collection: CommentCollection, duration: int
    ) -> tuple[list[TimestampMention], dict[str, object]]:
        cfg = self.config
        index = CommentIndex(collection)
        mentions: list[TimestampMention] = []
        invalid: list[str] = []
        out_of_range: list[str] = []
        index_comments = 0
        seen_texts: set[tuple[str, str]] = set()
        duplicates = 0
        navigation: list[str] = []

        for entry in index:
            parsed = parse_timestamps(entry.text)
            if not parsed:
                continue
            if self.navigation.matches(entry.text):
                navigation.append(entry.text[:120])
                continue
            key = (entry.author_id, entry.text.strip().lower())
            if key in seen_texts:
                duplicates += 1
                continue
            seen_texts.add(key)
            seconds: list[tuple[int, str]] = []
            for p in parsed:
                if p.seconds is None:
                    invalid.append(p.raw)
                elif p.seconds > duration:
                    out_of_range.append(p.raw)
                elif all(p.seconds != s for s, _ in seconds):
                    seconds.append((p.seconds, p.raw))
            if not seconds:
                continue
            weight = 1.0
            if len(seconds) > cfg.index_comment_threshold:
                weight = 1.0 / len(seconds)
                index_comments += 1
            mentions += [
                TimestampMention(
                    comment_id=entry.id,
                    author_id=entry.author_id,
                    seconds=s,
                    raw=raw,
                    is_reply=entry.is_reply,
                    weight=weight,
                )
                for s, raw in seconds
            ]
        diagnostics: dict[str, object] = {
            "mentions": len(mentions),
            "comments_with_timestamps": len({m.comment_id for m in mentions}),
            "invalid_timestamps": len(invalid),
            "out_of_range_timestamps": len(out_of_range),
            "out_of_range_examples": out_of_range[:5],
            "index_comments": index_comments,
            "duplicate_comments_ignored": duplicates,
            "navigation_comments_ignored": len(navigation),
            "navigation_examples": navigation[:5],
        }
        return mentions, diagnostics

    # ------------------------------------------------------------------ agrupamento

    def group(self, mentions: list[TimestampMention]) -> list[_Region]:
        cfg = self.config
        regions: list[list[TimestampMention]] = []
        for m in sorted(mentions, key=lambda x: x.seconds):
            if regions:
                cur = regions[-1]
                close = m.seconds - cur[-1].seconds <= cfg.window_seconds
                within_span = m.seconds - cur[0].seconds <= cfg.max_region_span_seconds
                if close and within_span:
                    cur.append(m)
                    continue
            regions.append([m])
        return [_Region(tuple(r)) for r in regions]

    # ------------------------------------------------------------------ analysis

    def analyze(self, video: Video, collection: CommentCollection | None) -> CriterionResult:
        cfg = self.config
        if not cfg.enabled:
            return CriterionResult.not_ok(
                video.id, self.criterion, CriterionStatus.DISABLED, VERSION, "desabilitado"
            )
        if collection is None:
            return CriterionResult.not_ok(
                video.id,
                self.criterion,
                CriterionStatus.UNAVAILABLE,
                VERSION,
                "comments not collected",
            )
        if collection.comments_disabled:
            return CriterionResult.not_ok(
                video.id,
                self.criterion,
                CriterionStatus.UNAVAILABLE,
                VERSION,
                "comments disabled",
            )

        index = CommentIndex(collection)
        mentions, diagnostics = self.extract_mentions(collection, video.duration_seconds)
        built: list[tuple[float, TimeInterval, TimestampEvidence, float]] = []

        for region in self.group(mentions):
            by_author: dict[str, list[TimestampMention]] = defaultdict(list)
            for m in region.mentions:
                by_author[m.author_id].append(m)
            if len(by_author) < cfg.min_unique_authors:
                continue
            weighted_authors = sum(max(m.weight for m in ms) for ms in by_author.values())
            likes_dedup = 0
            for ms in by_author.values():
                likes = [e.like_count for m in ms if (e := index.get(m.comment_id))]
                likes_dedup += max(likes, default=0)
            comment_ids = sorted({m.comment_id for m in region.mentions})
            replies = sum(e.reply_count for cid in comment_ids if (e := index.get(cid)))

            raw = (
                weighted_authors
                + cfg.likes_weight * math.log1p(likes_dedup)
                + cfg.replies_weight * math.log1p(replies)
            )
            seconds_weight: Counter[int] = Counter()
            for ms in by_author.values():
                for s in {m.seconds for m in ms}:
                    seconds_weight[s] += 1
            peak = min(seconds_weight.items(), key=lambda kv: (-kv[1], kv[0]))[0]
            first = max(region.mentions[0].seconds, peak - cfg.anchor_before_seconds)
            last = min(region.mentions[-1].seconds, peak + cfg.anchor_after_seconds)
            interval = TimeInterval(
                start=max(0.0, first - cfg.pre_roll_seconds),
                end=min(float(video.duration_seconds), last + cfg.default_moment_seconds),
            )
            evidence = TimestampEvidence(
                mentions=region.mentions,
                mention_count=len(region.mentions),
                comment_count=len(comment_ids),
                unique_authors=len(by_author),
                weighted_authors=round(weighted_authors, 4),
                likes_dedup=likes_dedup,
                total_replies=replies,
                peak_second=peak,
            )
            built.append((raw, interval, evidence, weighted_authors))

        scores = normalize_scores([b[0] for b in built], cfg.normalization)
        candidates = []
        for (raw, interval, ev, wa), score in zip(built, scores, strict=True):
            candidates.append(
                CandidateMoment(
                    video_id=video.id,
                    criterion=self.criterion,
                    interval=interval,
                    raw_score=round(raw, 6),
                    score=round(score, 6),
                    confidence=round(1 - math.exp(-wa / 2), 4),
                    evidence_count=ev.mention_count,
                    comment_ids=tuple(sorted({m.comment_id for m in ev.mentions})),
                    justification=(
                        f"{ev.unique_authors} author(s) cited {format_seconds(ev.peak_second)} "
                        f"({ev.mention_count} mentions, {ev.likes_dedup} dedup. likes, "
                        f"{ev.total_replies} replies)"
                    ),
                    algorithm_version=VERSION,
                    evidence=ev,
                )
            )
        diagnostics["regions"] = len(candidates)
        return CriterionResult(
            video_id=video.id,
            criterion=self.criterion,
            status=CriterionStatus.OK,
            algorithm_version=VERSION,
            candidates=tuple(sorted(candidates, key=lambda c: -c.score)),
            diagnostics=diagnostics,
        )
