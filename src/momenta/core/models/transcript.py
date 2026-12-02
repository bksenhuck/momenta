"""Segmented transcript with timestamps."""

from __future__ import annotations

import hashlib

from pydantic import model_validator

from momenta.core.models.base import DomainModel, TimeInterval


class TranscriptSegment(DomainModel):
    start: float
    end: float
    text: str

    @model_validator(mode="after")
    def _check(self) -> TranscriptSegment:
        if self.start < 0 or self.end < self.start:
            raise ValueError(f"invalid segment: start={self.start} end={self.end}")
        return self

    @property
    def interval(self) -> TimeInterval:
        return TimeInterval(start=self.start, end=self.end)


class Transcript(DomainModel):
    video_id: str
    source: str  # ex.: "faster-whisper", "file:vtt", "youtube-captions"
    language: str | None = None
    model: str | None = None
    segments: tuple[TranscriptSegment, ...]

    @model_validator(mode="after")
    def _sorted(self) -> Transcript:
        starts = [s.start for s in self.segments]
        if starts != sorted(starts):
            raise ValueError("segments must be sorted by start")
        return self

    @property
    def duration(self) -> float:
        return self.segments[-1].end if self.segments else 0.0

    def segments_between(self, start: float, end: float) -> list[TranscriptSegment]:
        return [s for s in self.segments if s.end > start and s.start < end]

    def text_between(self, start: float, end: float) -> str:
        return " ".join(s.text.strip() for s in self.segments_between(start, end)).strip()

    def content_hash(self) -> str:
        h = hashlib.sha256()
        for s in self.segments:
            h.update(f"{s.start:.2f}|{s.end:.2f}|{s.text}\n".encode())
        return h.hexdigest()[:16]
