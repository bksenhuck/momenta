"""Calibration (phase 10): compares the ranking with human labels and ablates weights.

Labels file format (YAML)::

    videos:
      Tq5ctdXE3EQ:
        - {start: "12:30", end: "14:05", note: "host's joke"}
        - {start: "1:02:10", end: "1:03:00"}

Metrics (macro-averaged across videos):

* precision@k: share of the top-k moments that overlap some label (± tolerance).
* recall@k: share of the labels covered by some top-k moment.
* hit@1: the first moment overlaps some label.

Variants re-rank the already persisted evidence (no collection, transcription
or embeddings), so trying weights is cheap. For comparability across
variants, the consolidation topic check is disabled during evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from momenta.aggregation.ranker import MomentRanker
from momenta.analysis.timestamps.parser import to_seconds
from momenta.core.models import Criterion, CriterionResult, FinalMoment, TimeInterval
from momenta.pipeline import Pipeline


@dataclass(frozen=True)
class Label:
    video_id: str
    interval: TimeInterval
    note: str = ""


@dataclass(frozen=True)
class VariantScore:
    name: str
    precision: float
    recall: float
    hit_at_1: float


@dataclass
class EvaluationReport:
    videos: int
    labels: int
    rows: list[VariantScore]
    notes: list[str] = field(default_factory=list)


def _time(value: Any) -> float:
    return float(value) if isinstance(value, int | float) else float(to_seconds(str(value)))


def load_labels(path: Path) -> dict[str, list[Label]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    out: dict[str, list[Label]] = {}
    for vid, items in (data.get("videos") or {}).items():
        out[str(vid)] = [
            Label(
                str(vid),
                TimeInterval(start=_time(it["start"]), end=_time(it["end"])),
                it.get("note", ""),
            )
            for it in items or []
        ]
    return out


def _hits(moment: FinalMoment, labels: list[Label], tolerance: float) -> bool:
    return any(moment.interval.gap_to(lb.interval) <= tolerance for lb in labels)


def score_ranking(
    moments: list[FinalMoment], labels: list[Label], k: int, tolerance: float
) -> tuple[float, float, float]:
    top = moments[:k]
    if not labels:
        return 0.0, 0.0, 0.0
    precision = sum(_hits(m, labels, tolerance) for m in top) / len(top) if top else 0.0
    covered = sum(any(m.interval.gap_to(lb.interval) <= tolerance for m in top) for lb in labels)
    hit1 = float(bool(top) and _hits(top[0], labels, tolerance))
    return precision, covered / len(labels), hit1


def weight_variants(base: dict[Criterion, float]) -> dict[str, dict[Criterion, float]]:
    variants = {"configured": dict(base), "uniform": dict.fromkeys(Criterion, 1.0)}
    for c in Criterion:
        variants[f"only {c.value}"] = {x: (1.0 if x is c else 0.0) for x in Criterion}
        if base.get(c, 0) > 0:
            variants[f"without {c.value}"] = {x: (0.0 if x is c else w) for x, w in base.items()}
    return variants


def evaluate_labels(
    pipe: Pipeline, labels: dict[str, list[Label]], *, k: int, tolerance: float
) -> EvaluationReport:
    cfg = pipe.ctx.config.aggregation
    notes: list[str] = []
    per_video: list[tuple[str, list[CriterionResult]]] = []
    for vid in labels:
        results = [res for c in Criterion if (res := pipe.load_criterion(vid, c))]
        if not results or pipe.load_video(vid) is None:
            notes.append(f"{vid}: no persisted evidence (run `momenta analyze`)")
            continue
        per_video.append((vid, results))

    rows: list[VariantScore] = []
    for name, weights in weight_variants(dict(cfg.weights)).items():
        if sum(weights.values()) <= 0:
            continue
        ranker = MomentRanker(
            cfg.model_copy(update={"weights": weights, "top_k": max(k, cfg.top_k)})
        )
        ps, rs, hs = [], [], []
        for vid, results in per_video:
            video = pipe.load_video(vid)
            assert video is not None
            moments = ranker.rank(
                video, results, pipe.load_transcript(vid), pipe.load_comments(vid)
            )
            p, r, h = score_ranking(moments, labels[vid], k, tolerance)
            ps.append(p)
            rs.append(r)
            hs.append(h)
        if ps:
            rows.append(VariantScore(name, sum(ps) / len(ps), sum(rs) / len(rs), sum(hs) / len(hs)))
    if len(per_video) < 5:
        notes.append(
            f"only {len(per_video)} labeled video(s); the spec recommends ≥ 5 before tuning weights"
        )
    return EvaluationReport(
        videos=len(per_video),
        labels=sum(len(labels[v]) for v, _ in per_video),
        rows=rows,
        notes=notes,
    )
