"""Domain ports (interfaces).

Concrete adapters (YouTube Data API, SQLite, faster-whisper, yt-dlp,
sentence-transformers) implement these protocols. Analysis modules and the
pipeline depend only on the ports, so implementations can be swapped and test
doubles injected.
"""

from momenta.core.interfaces.providers import (
    Embedder,
    ReplayProvider,
    SpeechRecognition,
    SpeechToText,
    TranscriptProvider,
    YouTubeGateway,
)
from momenta.core.interfaces.repositories import (
    ChannelRepository,
    RunRepository,
    StageRun,
    VideoRepository,
)

__all__ = [
    "ChannelRepository",
    "Embedder",
    "ReplayProvider",
    "RunRepository",
    "SpeechRecognition",
    "SpeechToText",
    "StageRun",
    "TranscriptProvider",
    "VideoRepository",
    "YouTubeGateway",
]
