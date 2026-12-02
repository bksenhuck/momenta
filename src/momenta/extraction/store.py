"""Local storage of step results: one JSON file per step and video.

Layout::

    <data_dir>/videos/<video_id>/
      metadata.json  comments.json  transcript.json  heatmap.json
      timestamps.json  semantic.json  engagement.json  replay.json
      moments.json

Each file is an envelope with cache metadata and the result under ``data``::

    {"step": "comments", "version": "...", "fingerprint": "...",
     "saved_at": "2026-12-01T21:15:10+00:00", "data": {...}}

Writes are atomic (temporary file + rename): an interrupted run never leaves a
half-written JSON behind.
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from momenta.core.models import DomainModel
from momenta.infrastructure.logging import get_logger

log = get_logger(__name__)
M = TypeVar("M", bound=BaseModel)


class StoredStep(DomainModel):
    """Envelope of a saved result (without ``data``)."""

    step: str
    version: str
    fingerprint: str
    saved_at: datetime


class VideoStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    def video_dir(self, video_id: str) -> Path:
        return self.root / video_id

    def path(self, video_id: str, step: str) -> Path:
        return self.video_dir(video_id) / f"{step}.json"

    # ------------------------------------------------------------------ read

    def _raw(self, video_id: str, step: str) -> dict[str, Any] | None:
        p = self.path(video_id, step)
        if not p.exists():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            log.warning(
                "unreadable step file; it will be recreated",
                extra={"path": str(p), "error": str(exc)[:200]},
            )
            return None
        return data if isinstance(data, dict) else None

    def info(self, video_id: str, step: str) -> StoredStep | None:
        raw = self._raw(video_id, step)
        if raw is None:
            return None
        try:
            return StoredStep.model_validate({k: v for k, v in raw.items() if k != "data"})
        except ValidationError:
            return None

    def read(self, video_id: str, step: str, model: type[M]) -> M | None:
        raw = self._raw(video_id, step)
        if raw is None or "data" not in raw:
            return None
        try:
            return model.model_validate(raw["data"])
        except ValidationError:
            # old/incompatible format: treated as missing, so the step runs again
            log.warning(
                "incompatible saved result; it will be recreated",
                extra={"video_id": video_id, "step": step},
            )
            return None

    def video_ids(self) -> list[str]:
        if not self.root.exists():
            return []
        return sorted(p.name for p in self.root.iterdir() if p.is_dir())

    # ------------------------------------------------------------------ write

    def write(
        self, video_id: str, step: str, result: BaseModel, *, version: str, fingerprint: str
    ) -> Path:
        envelope = {
            "step": step,
            "version": version,
            "fingerprint": fingerprint,
            "saved_at": datetime.now(UTC).isoformat(),
            "data": result.model_dump(mode="json"),
        }
        target = self.path(video_id, step)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{step}.", suffix=".tmp")
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(envelope, fh, ensure_ascii=False, indent=2)
            tmp.replace(target)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return target

    def delete(self, video_id: str, step: str) -> None:
        self.path(video_id, step).unlink(missing_ok=True)
