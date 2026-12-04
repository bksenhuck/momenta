"""Audio-only download from YouTube via yt-dlp (UNOFFICIAL source, opt-in).

Used by the ``audio`` provider when no user-provided file exists, so the episode can
be transcribed locally with faster-whisper. Disabled by default
(``transcription.download_audio: false``): downloading media from YouTube conflicts
with its Terms of Service. See docs/decisions/0003.

Only the best audio-only stream is fetched, in its original container (no
re-encoding: ffmpeg decodes it later).
"""

from __future__ import annotations

from pathlib import Path

from momenta.core.exceptions import ConfigurationError, TransientServiceError
from momenta.core.models import Video
from momenta.infrastructure.logging import get_logger

log = get_logger(__name__)


class YouTubeAudioDownloader:
    def __init__(self, directory: Path) -> None:
        self._dir = directory

    def download(self, video: Video) -> Path:
        try:
            import yt_dlp
        except ImportError as exc:
            raise ConfigurationError(
                "yt-dlp is not installed: pip install 'momenta[youtube-public]'"
            ) from exc
        self._dir.mkdir(parents=True, exist_ok=True)
        opts = {
            "quiet": True,
            "no_warnings": True,
            "noprogress": True,
            "format": "bestaudio/best",
            "outtmpl": str(self._dir / f"{video.id}.%(ext)s"),
            "overwrites": True,
        }
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(video.url, download=True)
                path = Path(ydl.prepare_filename(info))
        except yt_dlp.utils.DownloadError as exc:
            raise TransientServiceError(f"yt-dlp: {exc}") from exc
        if not path.is_file():
            raise TransientServiceError(f"yt-dlp: audio file not found after download ({path})")
        log.info(
            "audio downloaded",
            extra={"file": path.name, "mb": round(path.stat().st_size / 1e6, 1)},
        )
        return path
