"""Experiment 01 - Feasibility of the 'Most Replayed' signal and public captions.

Question: can we get, without authentication and without circumventing restrictions,
the 'Most Replayed' intensity curve and the captions of a public video?

Method: ``yt-dlp`` in metadata-only mode (``download=False``, ``skip_download``),
which reads the same public data the watch page sends to the browser.
No audio/video is downloaded.

Usage:
    .venv/bin/python experiments/exp01_most_replayed.py <video_id> [<video_id> ...]

Output: summary on stdout and JSON in experiments/output/exp01_<video_id>.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import yt_dlp

OUT = Path(__file__).parent / "output"


def probe(video_id: str) -> dict[str, object]:
    opts = {"quiet": True, "skip_download": True, "no_warnings": True}
    t0 = time.perf_counter()
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=False)
    elapsed = time.perf_counter() - t0
    heatmap = info.get("heatmap") or []
    subs = info.get("subtitles") or {}
    auto = info.get("automatic_captions") or {}
    values = [p["value"] for p in heatmap]
    return {
        "video_id": video_id,
        "title": info.get("title"),
        "duration": info.get("duration"),
        "elapsed_s": round(elapsed, 2),
        "heatmap_points": len(heatmap),
        "heatmap_first": heatmap[:3],
        "heatmap_value_range": [min(values), max(values)] if values else None,
        "manual_subtitle_langs": sorted(subs)[:20],
        "auto_caption_langs_count": len(auto),
        "auto_caption_original": [k for k in auto if k.endswith("-orig")],
        "yt_dlp_version": yt_dlp.version.__version__,
    }


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for vid in sys.argv[1:]:
        try:
            r = probe(vid)
        except Exception as exc:  # experiment: record and move on
            r = {"video_id": vid, "error": repr(exc)}
        (OUT / f"exp01_{vid}.json").write_text(json.dumps(r, indent=2, ensure_ascii=False))
        print(json.dumps(r, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
