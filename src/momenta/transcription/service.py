"""Transcription service: tries providers in order until one returns a transcript.

A missing transcript is not fatal: the pipeline records which analyses are
compromised (semantic) and carries on.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from momenta.core.exceptions import ConfigurationError, ExternalServiceError, MomentaError
from momenta.core.interfaces import TranscriptProvider
from momenta.core.models import Transcript, Video
from momenta.infrastructure.logging import get_logger
from momenta.transcription.config import TranscriptionConfig

log = get_logger(__name__)


@dataclass
class TranscriptionOutcome:
    transcript: Transcript | None
    attempts: list[str] = field(default_factory=list)  # "provider: resultado"


class TranscriptionService:
    def __init__(self, providers: Sequence[TranscriptProvider]) -> None:
        self._providers = list(providers)

    @property
    def provider_names(self) -> list[str]:
        return [p.name for p in self._providers]

    def transcribe(self, video: Video) -> TranscriptionOutcome:
        outcome = TranscriptionOutcome(transcript=None)
        for provider in self._providers:
            try:
                transcript = provider.fetch(video)
            except ConfigurationError:
                raise
            except (ExternalServiceError, MomentaError) as exc:
                outcome.attempts.append(f"{provider.name}: error ({exc})")
                log.warning(
                    "transcription provider failed",
                    extra={"provider": provider.name, "error": str(exc)},
                )
                continue
            if transcript is None or not transcript.segments:
                outcome.attempts.append(f"{provider.name}: no data")
                continue
            outcome.attempts.append(f"{provider.name}: ok ({len(transcript.segments)} segmentos)")
            outcome.transcript = transcript
            return outcome
        return outcome


def build_transcription_service(
    config: TranscriptionConfig, data_dir: Path
) -> TranscriptionService:
    """Build the provider chain from the configuration (composition root)."""

    def resolve(p: Path) -> Path:
        return p if p.is_absolute() else data_dir / p

    providers: list[TranscriptProvider] = []
    for name in config.providers:
        if name == "file":
            from momenta.transcription.providers.file import FileTranscriptProvider

            providers.append(FileTranscriptProvider(resolve(config.transcripts_dir)))
        elif name == "audio":
            from momenta.transcription.providers.whisper import (
                AudioFileTranscriptProvider,
                FasterWhisperSTT,
            )

            downloader = None
            if config.download_audio:
                from momenta.transcription.providers.youtube_audio import YouTubeAudioDownloader

                downloader = YouTubeAudioDownloader(resolve(config.audio_dir))
            providers.append(
                AudioFileTranscriptProvider(
                    resolve(config.audio_dir),
                    FasterWhisperSTT(config.whisper),
                    config.whisper.language,
                    downloader=downloader,
                    keep_audio=config.keep_audio,
                )
            )
        elif name == "youtube_captions" and config.enable_youtube_captions:
            from momenta.transcription.providers.youtube_captions import YouTubeCaptionsProvider

            providers.append(YouTubeCaptionsProvider(config.caption_languages))
    return TranscriptionService(providers)
