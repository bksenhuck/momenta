"""Experiment 04 - Partial validation on a real video WITHOUT a YouTube Data API key.

Exercises real integrations that do not depend on the official API:
* public captions (``youtube_captions`` provider) -> segmented transcript;
* Most Replayed heatmap (yt-dlp) -> ``replay`` criterion;
* ranking with comment criteria *unavailable* (weights redistributed);
* HTML/JSON/CSV reports.

Video metadata comes from yt-dlp only in this experiment (the real pipeline uses the
official API). Database and reports go to ``experiments/output/exp04``.

Uso:
    .venv/bin/python experiments/exp04_real_video_partial.py Tq5ctdXE3EQ
"""

from __future__ import annotations

import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import yt_dlp

from momenta.core.models import Video
from momenta.infrastructure.logging import configure_logging
from momenta.infrastructure.settings import AppConfig, Settings
from momenta.pipeline import Pipeline, PipelineContext
from momenta.reporting import ReportService

OUT = Path(__file__).parent / "output" / "exp04"


def video_from_ytdlp(video_id: str) -> Video:
    with yt_dlp.YoutubeDL({"quiet": True, "skip_download": True, "no_warnings": True}) as ydl:
        info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=False)
    return Video(
        id=video_id,
        channel_id=info["channel_id"],
        title=info["title"],
        published_at=datetime.strptime(info["upload_date"], "%Y%m%d").replace(tzinfo=UTC),
        duration_seconds=int(info["duration"]),
        view_count=info.get("view_count"),
        like_count=info.get("like_count"),
        comment_count=info.get("comment_count"),
    )


def main(video_id: str) -> None:
    configure_logging("INFO")
    OUT.mkdir(parents=True, exist_ok=True)
    config = AppConfig.model_validate(
        {
            "replay": {"enabled": True},
            "transcription": {"providers": ["youtube_captions"], "enable_youtube_captions": True},
        }
    )
    ctx = PipelineContext(
        settings=Settings(data_dir=OUT, reports_dir=OUT / "reports", database_url=None),
        config=config,
    )
    pipe = Pipeline(ctx)
    video = video_from_ytdlp(video_id)
    ctx.repo.save_videos([video])

    t0 = time.perf_counter()
    result, report = pipe.analyze_video(video, collect=False)
    elapsed = time.perf_counter() - t0
    assert result is not None, report.failed

    transcript = ctx.repo.get_transcript(video_id)
    print(f"\nvideo: {video.title} ({video.duration_seconds}s)")
    print(f"total time: {elapsed:.1f}s")
    if transcript:
        print(f"transcript: {len(transcript.segments)} segments, source={transcript.source}")
        for s in transcript.segments[100:103]:
            print(f"   [{s.start:7.1f}-{s.end:7.1f}] {s.text}")
    for c, s in result.criteria.items():
        status = f"{s.status.value:<12} candidatos={s.candidate_count}"
        print(f"criterion {c.value:<11} {status} {s.reason or ''}")
    print("\nranking:")
    for m in result.moments:
        print(
            f"  #{m.rank} {m.interval.start:7.0f}-{m.interval.end:7.0f}s score={m.final_score:.2f} "
            f"weights={ {k.value: round(v, 2) for k, v in m.effective_weights.items()} }"
        )
        print(f"      {m.title}")
    print("\nwarnings:", *result.warnings, sep="\n  - ")
    paths = ReportService(OUT / "reports").write([result], ["html", "json", "csv"])
    print("\nreports:", *paths, sep="\n  ")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "Tq5ctdXE3EQ")
