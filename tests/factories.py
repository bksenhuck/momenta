"""Builders of synthetic test data."""

from __future__ import annotations

import itertools
from datetime import UTC, datetime

from momenta.core.models import (
    CandidateMoment,
    Comment,
    CommentCollection,
    CommentReply,
    Criterion,
    CriterionResult,
    CriterionStatus,
    ReplayEvidence,
    TimeInterval,
    Transcript,
    TranscriptSegment,
    Video,
)

_ids = itertools.count(1)
T0 = datetime(2026, 1, 1, tzinfo=UTC)


def video(vid: str = "vid1", duration: int = 3600, **kw: object) -> Video:
    data: dict[str, object] = {
        "id": vid,
        "channel_id": "UCtest",
        "title": f"Episode {vid}",
        "published_at": T0,
        "duration_seconds": duration,
        "view_count": 1000,
        "comment_count": 100,
    }
    data.update(kw)
    return Video.model_validate(data)


def reply(text: str, author: str, likes: int = 0, parent: str = "p") -> CommentReply:
    return CommentReply(
        id=f"r{next(_ids)}",
        parent_id=parent,
        author_id=author,
        author_name=author,
        text=text,
        like_count=likes,
        published_at=T0,
    )


def comment(
    text: str,
    author: str | None = None,
    likes: int = 0,
    replies: list[tuple[str, str]] | None = None,
    reply_count: int | None = None,
    video_id: str = "vid1",
) -> Comment:
    cid = f"c{next(_ids)}"
    rs = tuple(reply(t, a, parent=cid) for t, a in (replies or []))
    return Comment(
        id=cid,
        video_id=video_id,
        author_id=author or f"author-{cid}",
        author_name=author or cid,
        text=text,
        like_count=likes,
        reply_count=reply_count if reply_count is not None else len(rs),
        published_at=T0,
        replies=rs,
    )


def collection(comments: list[Comment], video_id: str = "vid1", **kw: object) -> CommentCollection:
    return CommentCollection(video_id=video_id, comments=tuple(comments), **kw)  # type: ignore[arg-type]


def transcript(texts: list[tuple[float, float, str]], video_id: str = "vid1") -> Transcript:
    return Transcript(
        video_id=video_id,
        source="test",
        segments=tuple(TranscriptSegment(start=s, end=e, text=t) for s, e, t in texts),
    )


def candidate(
    criterion: Criterion,
    start: float,
    end: float,
    score: float = 0.5,
    *,
    video_id: str = "vid1",
    comment_ids: tuple[str, ...] = (),
) -> CandidateMoment:
    return CandidateMoment(
        video_id=video_id,
        criterion=criterion,
        interval=TimeInterval(start=start, end=end),
        raw_score=score,
        score=score,
        confidence=0.8,
        evidence_count=1,
        comment_ids=comment_ids,
        justification=f"{criterion.value} test",
        algorithm_version="test",
        evidence=ReplayEvidence(
            peak_intensity=score, mean_intensity=score, peak_second=start, baseline=0.1
        ),
    )


def result(
    criterion: Criterion,
    candidates: list[CandidateMoment] | None = None,
    status: CriterionStatus = CriterionStatus.OK,
    video_id: str = "vid1",
) -> CriterionResult:
    return CriterionResult(
        video_id=video_id,
        criterion=criterion,
        status=status,
        algorithm_version="test",
        candidates=tuple(candidates or ()),
    )
