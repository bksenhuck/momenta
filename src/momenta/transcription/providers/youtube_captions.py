"""Public YouTube captions via yt-dlp (UNOFFICIAL source, opt-in).

The official API (captions.download) requires OAuth from the video owner - not
viable for third-party channels. This provider reads the caption tracks the public
watch page offers to any visitor, with no authentication and no audio/video
download. Disabled by default: automated use of the public page may conflict with
YouTube's Terms of Service. See docs/decisions/0004.

Preference: manual caption in the preferred language > original automatic
(``<lang>-orig``) > automatic in the language.
"""

from __future__ import annotations

from typing import Any

from momenta.core.exceptions import ConfigurationError, TransientServiceError
from momenta.core.models import Transcript, Video
from momenta.infrastructure.logging import get_logger
from momenta.transcription.formats import merge_short_segments, parse_json3

log = get_logger(__name__)


def _pick_track(info: dict[str, Any], languages: list[str]) -> tuple[str, str, bool] | None:
    """Return (json3_url, language, automatic?)."""
    manual = info.get("subtitles") or {}
    auto = info.get("automatic_captions") or {}

    def json3(tracks: list[dict[str, Any]]) -> str | None:
        return next((t["url"] for t in tracks if t.get("ext") == "json3"), None)

    for lang in languages:
        for key in [k for k in manual if k == lang or k.startswith(f"{lang}-")]:
            if key != "live_chat" and (url := json3(manual[key])):
                return url, key, False
    for lang in languages:
        for key in (f"{lang}-orig", lang):
            if key in auto and (url := json3(auto[key])):
                return url, key, True
    # none preferred: use the original automatic track, any language
    for key, tracks in auto.items():
        if key.endswith("-orig") and (url := json3(tracks)):
            return url, key, True
    return None


class YouTubeCaptionsProvider:
    def __init__(self, languages: list[str]) -> None:
        self._languages = languages

    @property
    def name(self) -> str:
        return "youtube_captions"

    def fetch(self, video: Video) -> Transcript | None:
        try:
            import yt_dlp
        except ImportError as exc:
            raise ConfigurationError(
                "yt-dlp is not installed: pip install 'momenta[youtube-public]'"
            ) from exc
        opts = {"quiet": True, "no_warnings": True, "skip_download": True}
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(video.url, download=False)
                track = _pick_track(info, self._languages)
                if track is None:
                    return None
                url, lang, automatic = track
                content = ydl.urlopen(url).read().decode("utf-8")
        except yt_dlp.utils.DownloadError as exc:
            raise TransientServiceError(f"yt-dlp: {exc}") from exc
        segments = merge_short_segments(parse_json3(content))
        if not segments:
            return None
        log.info("public caption fetched", extra={"lang": lang, "automatic": automatic})
        return Transcript(
            video_id=video.id,
            source="youtube_captions:auto" if automatic else "youtube_captions:manual",
            language=lang.removesuffix("-orig"),
            segments=tuple(segments),
        )
