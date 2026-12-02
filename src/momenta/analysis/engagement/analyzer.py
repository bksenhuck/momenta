"""Criterion 3 - collective engagement.

Measures the *intensity* of interest around comment groups already
located in time by other criteria (``CandidateMoment.comment_ids``).
Depends only on the contract, not on the other analyzers' internals.

Per group (``engagement-1.0``):

* Participants = authors of the group's comments + authors of replies to them.
* ``effective_participants`` = inverse Simpson ``1/Σ pᵢ²`` over each participant's
  share of contributions. 10 people with 1 comment each => 10;
  1 person with 10 comments => 1.
* ``diversity_ratio`` = effective / total contributions (1 = all distinct).
* ``likes_dedup`` = Σ per author of the highest like count among their contributions
  (an author does not multiply their weight by posting several times).

``raw = (a·log1p(likes_dedup) + b·log1p(reply_authors) + c·log1p(effective))
        · diversity_ratio^γ``

Volume (likes) and diversity (effective participants) enter separately,
and concentration in few authors reduces the score multiplicatively.
"""

from __future__ import annotations

import math
from collections import Counter

from momenta.analysis.common import CommentEntry, CommentIndex
from momenta.analysis.engagement.config import EngagementConfig
from momenta.core.models import (
    CandidateMoment,
    CommentCollection,
    Criterion,
    CriterionResult,
    CriterionStatus,
    EngagementEvidence,
    Video,
)
from momenta.core.scoring import normalize_scores

VERSION = "engagement-1.0"


def inverse_simpson(counts: list[int]) -> float:
    total = sum(counts)
    if total == 0:
        return 0.0
    return 1.0 / sum((c / total) ** 2 for c in counts)


class EngagementAnalyzer:
    criterion = Criterion.ENGAGEMENT
    version = VERSION

    def __init__(self, config: EngagementConfig) -> None:
        self.config = config

    def measure(
        self, index: CommentIndex, comment_ids: tuple[str, ...], source: Criterion
    ) -> EngagementEvidence | None:
        entries = [e for cid in comment_ids if (e := index.get(cid))]
        if len(entries) < self.config.min_comments:
            return None
        group_ids = {e.id for e in entries}
        replies: list[CommentEntry] = []
        for e in entries:
            if not e.is_reply:
                replies += [r for r in index.replies_of(e.id) if r.id not in group_ids]
        contributions = entries + replies
        per_author = Counter(c.author_id for c in contributions)
        best_like: dict[str, int] = {}
        for c in contributions:
            best_like[c.author_id] = max(best_like.get(c.author_id, 0), c.like_count)
        effective = inverse_simpson(list(per_author.values()))
        return EngagementEvidence(
            source_criterion=source,
            comment_count=len(entries),
            unique_authors=len({e.author_id for e in entries}),
            effective_authors=round(effective, 4),
            diversity_ratio=round(min(1.0, effective / len(contributions)), 4),
            total_likes=sum(c.like_count for c in contributions),
            likes_dedup=sum(best_like.values()),
            reply_count=sum(e.reply_count for e in entries),
            unique_reply_authors=len({r.author_id for r in replies}),
        )

    def raw_score(self, ev: EngagementEvidence) -> float:
        cfg = self.config
        base = (
            cfg.likes_weight * math.log1p(ev.likes_dedup)
            + cfg.reply_authors_weight * math.log1p(ev.unique_reply_authors)
            + cfg.participants_weight * math.log1p(ev.effective_authors)
        )
        return float(base * ev.diversity_ratio**cfg.diversity_exponent)

    def analyze(
        self,
        video: Video,
        collection: CommentCollection | None,
        anchored: list[CandidateMoment],
    ) -> CriterionResult:
        if not self.config.enabled:
            return CriterionResult.not_ok(
                video.id, self.criterion, CriterionStatus.DISABLED, VERSION, "desabilitado"
            )
        if collection is None or collection.comments_disabled:
            return CriterionResult.not_ok(
                video.id, self.criterion, CriterionStatus.UNAVAILABLE, VERSION, "no comments"
            )

        index = CommentIndex(collection)
        built: list[tuple[CandidateMoment, EngagementEvidence, float]] = []
        seen: set[frozenset[str]] = set()
        for source in anchored:
            key = frozenset(source.comment_ids)
            if not key or key in seen:
                continue
            seen.add(key)
            ev = self.measure(index, source.comment_ids, source.criterion)
            if ev is not None:
                built.append((source, ev, self.raw_score(ev)))

        scores = normalize_scores([b[2] for b in built], self.config.normalization)
        candidates = [
            CandidateMoment(
                video_id=video.id,
                criterion=self.criterion,
                interval=source.interval,
                raw_score=round(raw, 6),
                score=round(score, 6),
                confidence=round(1 - math.exp(-ev.effective_authors / 3), 4),
                evidence_count=ev.comment_count,
                comment_ids=source.comment_ids,
                justification=(
                    f"{ev.likes_dedup} likes (dedup. per author), "
                    f"{ev.unique_reply_authors} reply authors, "
                    f"{ev.effective_authors:.1f} participantes efetivos "
                    f"(diversidade {ev.diversity_ratio:.2f})"
                ),
                algorithm_version=VERSION,
                evidence=ev,
            )
            for (source, ev, raw), score in zip(built, scores, strict=True)
        ]
        return CriterionResult(
            video_id=video.id,
            criterion=self.criterion,
            status=CriterionStatus.OK,
            algorithm_version=VERSION,
            candidates=tuple(sorted(candidates, key=lambda c: -c.score)),
            diagnostics={"groups_evaluated": len(built), "groups_received": len(anchored)},
        )
