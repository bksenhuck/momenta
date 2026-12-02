"""CSV report: one row per moment, flat columns for exploration."""

from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path

from momenta.analysis.common import format_seconds
from momenta.compilation import Compilation
from momenta.core.models import AnalysisResult, Criterion

COLUMNS = [
    "video_id",
    "video_title",
    "rank",
    "title",
    "start_s",
    "end_s",
    "start",
    "end",
    "url",
    "final_score",
    *[f"score_{c.value}" for c in Criterion],
    *[f"weight_{c.value}" for c in Criterion],
    "criteria_present",
    "comment_count",
    "unique_authors",
    "total_likes",
    "total_replies",
    "replay_intensity",
    "semantic_confidence",
    "transcript_excerpt",
    "justification",
]


def rows(result: AnalysisResult) -> Iterable[dict[str, object]]:
    for m in result.moments:
        row: dict[str, object] = {
            "video_id": result.video.id,
            "video_title": result.video.title,
            "rank": m.rank,
            "title": m.title,
            "start_s": round(m.interval.start, 1),
            "end_s": round(m.interval.end, 1),
            "start": format_seconds(m.interval.start),
            "end": format_seconds(m.interval.end),
            "url": m.url,
            "final_score": round(m.final_score, 4),
            "criteria_present": ";".join(c.value for c in m.criteria_present),
            "comment_count": m.comment_count,
            "unique_authors": m.unique_authors,
            "total_likes": m.total_likes,
            "total_replies": m.total_replies,
            "replay_intensity": m.replay_intensity if m.replay_intensity is not None else "",
            "semantic_confidence": (
                m.semantic_confidence if m.semantic_confidence is not None else ""
            ),
            "transcript_excerpt": m.transcript_excerpt or "",
            "justification": m.justification,
        }
        for c in Criterion:
            s = m.criterion_scores.get(c)
            row[f"score_{c.value}"] = "" if s is None else round(s, 4)
            row[f"weight_{c.value}"] = round(m.effective_weights.get(c, 0.0), 4)
        yield row


def write_csv(results: list[AnalysisResult], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        for r in results:
            writer.writerows(rows(r))
    return path


COMPILATION_COLUMNS = [
    "position",
    "tier",
    "selected",
    "cumulative_s",
    "video_id",
    "video_title",
    "episode_rank",
    "title",
    "start",
    "end",
    "start_s",
    "end_s",
    "duration_s",
    "url",
    "replay_share",
    "time_share",
    "concentration",
    "estimated_replay_views",
    "unique_authors",
    "total_likes",
    "total_replies",
    "replay_signal",
    "comment_signal",
    "episode_score",
    "global_score",
    "transcript_excerpt",
]


def _opt(value: float | None, digits: int = 4) -> object:
    return "" if value is None else round(value, digits)


def write_compilation_csv(compilation: Compilation, path: Path) -> Path:
    """One row per moment, in compilation order (``selected`` = within the budget)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COMPILATION_COLUMNS)
        writer.writeheader()
        for m in compilation.moments:
            writer.writerow(
                {
                    "position": m.position,
                    "tier": m.tier.value,
                    "selected": int(m.selected),
                    "cumulative_s": round(m.cumulative_seconds, 1),
                    "video_id": m.video_id,
                    "video_title": m.video_title,
                    "episode_rank": m.episode_rank,
                    "title": m.title,
                    "start": format_seconds(m.interval.start),
                    "end": format_seconds(m.interval.end),
                    "start_s": round(m.interval.start, 1),
                    "end_s": round(m.interval.end, 1),
                    "duration_s": round(m.duration_seconds, 1),
                    "url": m.url,
                    "replay_share": _opt(m.replay_share),
                    "time_share": _opt(m.time_share),
                    "concentration": _opt(m.concentration, 2),
                    "estimated_replay_views": _opt(m.estimated_replay_views, 0),
                    "unique_authors": m.unique_authors,
                    "total_likes": m.total_likes,
                    "total_replies": m.total_replies,
                    "replay_signal": _opt(m.replay_signal),
                    "comment_signal": round(m.comment_signal, 4),
                    "episode_score": round(m.episode_score, 4),
                    "global_score": round(m.global_score, 4),
                    "transcript_excerpt": m.transcript_excerpt or "",
                }
            )
    return path
