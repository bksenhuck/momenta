from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ProviderName = Literal["file", "audio", "youtube_captions"]


class WhisperConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = "large-v3"
    device: Literal["auto", "cuda", "cpu"] = "auto"
    compute_type: str = "auto"  # auto => float16 na GPU, int8 na CPU
    language: str | None = None  # None => automatic detection
    vad_filter: bool = True
    beam_size: int = Field(default=5, ge=1)


def _default_providers() -> list[ProviderName]:
    return ["file", "audio", "youtube_captions"]


class TranscriptionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Attempt order. The first provider that returns a transcript wins.
    providers: list[ProviderName] = Field(default_factory=_default_providers)
    # Relative to MOMENTA_DATA_DIR when not absolute.
    transcripts_dir: Path = Path("transcripts")
    audio_dir: Path = Path("audio")
    # Unofficial source (public page via yt-dlp). Opt-in: see ADR 0004.
    enable_youtube_captions: bool = False
    caption_languages: list[str] = Field(default_factory=lambda: ["pt", "en"])
    # Unofficial source: when no audio file exists, download the audio-only stream
    # with yt-dlp for the `audio` provider (faster-whisper). Opt-in: see ADR 0003.
    download_audio: bool = False
    keep_audio: bool = False  # keep downloaded files in audio_dir (re-transcribe later)
    whisper: WhisperConfig = Field(default_factory=WhisperConfig)
