"""User-provided transcripts: ``<transcripts_dir>/<video_id>.{json,vtt,srt}``."""

from __future__ import annotations

from pathlib import Path

from momenta.core.models import Transcript, Video
from momenta.transcription.formats import parse_cues, parse_json_segments


class FileTranscriptProvider:
    EXTENSIONS = (".json", ".vtt", ".srt")

    def __init__(self, directory: Path) -> None:
        self._dir = directory

    @property
    def name(self) -> str:
        return "file"

    def fetch(self, video: Video) -> Transcript | None:
        for ext in self.EXTENSIONS:
            path = self._dir / f"{video.id}{ext}"
            if path.is_file():
                content = path.read_text(encoding="utf-8")
                segments = parse_json_segments(content) if ext == ".json" else parse_cues(content)
                return Transcript(
                    video_id=video.id, source=f"file:{ext[1:]}", segments=tuple(segments)
                )
        return None
