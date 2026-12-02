"""'Most Replayed' heatmap source via yt-dlp (NOT official).

This data is not in the YouTube Data API v3. yt-dlp reads the same structure the
public watch page delivers to the browser (no authentication, no media
download, no circumvention of restrictions). Site changes may break this source
at any time - which is why it is isolated here and the criterion is optional.
Ver docs/experiments/01-most-replayed.md e docs/decisions/0004-most-replayed.md.
"""

from __future__ import annotations

from momenta.core.exceptions import ConfigurationError, TransientServiceError
from momenta.core.models import HeatmapPoint, ReplayHeatmap, Video


class YtDlpReplayProvider:
    @property
    def name(self) -> str:
        return "yt-dlp"

    def fetch_heatmap(self, video: Video) -> ReplayHeatmap | None:
        try:
            import yt_dlp
        except ImportError as exc:
            raise ConfigurationError(
                "yt-dlp is not installed. Install it with: pip install 'momenta[youtube-public]'"
            ) from exc
        opts = {"quiet": True, "no_warnings": True, "skip_download": True}
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(video.url, download=False)
        except yt_dlp.utils.DownloadError as exc:
            raise TransientServiceError(f"yt-dlp: {exc}") from exc
        raw = info.get("heatmap") or []
        if not raw:
            return None
        points = tuple(
            HeatmapPoint(
                start=float(p["start_time"]),
                end=float(p["end_time"]),
                intensity=min(1.0, max(0.0, float(p["value"]))),
            )
            for p in raw
        )
        return ReplayHeatmap(video_id=video.id, source=self.name, points=points)
