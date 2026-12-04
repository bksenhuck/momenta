"""Ports for external services and ML models."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal, NamedTuple, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

from momenta.core.models import (
    Channel,
    CommentCollection,
    Playlist,
    ReplayHeatmap,
    Transcript,
    TranscriptSegment,
    Video,
)


@runtime_checkable
class YouTubeGateway(Protocol):
    """Official source of metadata and comments."""

    def get_channel(self, channel_id: str) -> Channel: ...

    def list_videos(
        self, channel: Channel, limit: int, min_duration_seconds: int = 0
    ) -> list[Video]: ...

    def get_playlist(self, playlist_id: str) -> Playlist: ...

    def list_playlist_videos(
        self, playlist_id: str, limit: int | None = None, min_duration_seconds: int = 0
    ) -> list[Video]: ...

    def get_videos(self, video_ids: list[str]) -> list[Video]: ...

    def get_comments(self, video: Video, max_comments: int) -> CommentCollection: ...


class SpeechRecognition(NamedTuple):
    segments: list[TranscriptSegment]
    language: str | None  # detected (or forced) language, e.g. "pt"


@runtime_checkable
class SpeechToText(Protocol):
    """Speech recognition engine: audio file -> timestamped segments + language."""

    @property
    def name(self) -> str: ...

    def transcribe(self, audio_path: Path, language: str | None = None) -> SpeechRecognition: ...


@runtime_checkable
class TranscriptProvider(Protocol):
    """Fetch a video's transcript from some source.

    Returns ``None`` when the source has no transcript for the video - that
    is not an error; the transcription service tries the next provider.
    """

    @property
    def name(self) -> str: ...

    def fetch(self, video: Video) -> Transcript | None: ...


EmbeddingRole = Literal["query", "passage"]


@runtime_checkable
class Embedder(Protocol):
    """Produce L2-normalized embeddings (cosine similarity = dot product).

    ``role`` supports asymmetric models (e.g. E5 uses "query:"/"passage:" prefixes);
    symmetric models ignore it. Comments are queries; transcript excerpts are
    passages.
    """

    @property
    def name(self) -> str: ...

    def embed(
        self, texts: Sequence[str], role: EmbeddingRole = "query"
    ) -> npt.NDArray[np.float32]: ...


@runtime_checkable
class ReplayProvider(Protocol):
    """Source of the 'Most Replayed' signal. ``None`` when the video has no such data."""

    @property
    def name(self) -> str: ...

    def fetch_heatmap(self, video: Video) -> ReplayHeatmap | None: ...
