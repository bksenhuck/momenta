"""Validation against the REAL YouTube Data API (phase 0, items 1-3).

Run with:  MOMENTA_YOUTUBE_API_KEY=... pytest -m network tests/integration/test_youtube_live.py
Approximate cost: ~10 quota units.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from momenta.infrastructure.http import default_client
from momenta.infrastructure.settings import Settings
from momenta.ingestion.youtube import CollectionConfig, YouTubeDataApiClient

pytestmark = pytest.mark.network
ROOT = Path(__file__).resolve().parents[2]
VIDEO_ID = "Tq5ctdXE3EQ"


@pytest.fixture(scope="module")
def yt() -> YouTubeDataApiClient:
    secret = Settings(_env_file=ROOT / ".env").youtube_api_key  # type: ignore[call-arg]
    key = secret.get_secret_value() if secret else os.environ.get("MOMENTA_YOUTUBE_API_KEY")
    if not key:
        pytest.skip("MOMENTA_YOUTUBE_API_KEY is not set")
    return YouTubeDataApiClient(
        key, CollectionConfig(max_reply_threads_per_video=3, quota_budget=50), default_client()
    )


def test_video_metadata_and_channel(yt: YouTubeDataApiClient) -> None:
    video = yt.get_videos([VIDEO_ID])[0]
    assert video.duration_seconds > 600 and video.privacy_status == "public"
    channel = yt.get_channel(video.channel_id)
    assert channel.uploads_playlist_id.startswith("UU")
    recent = yt.list_videos(channel, limit=2, min_duration_seconds=600)
    assert 1 <= len(recent) <= 2


def test_comments_pagination_and_replies(yt: YouTubeDataApiClient) -> None:
    video = yt.get_videos([VIDEO_ID])[0]
    coll = yt.get_comments(video, max_comments=150)  # forces 2 pages
    assert len(coll.comments) > 100
    assert all(c.video_id == VIDEO_ID for c in coll.comments)
    completed = [c for c in coll.comments if c.reply_count > 5]
    if completed:
        top = max(completed, key=lambda c: c.reply_count)
        assert len(top.replies) > 5, "replies beyond the 5 embedded ones should be fetched"
    print(f"quota used: {yt.quota.used}")
