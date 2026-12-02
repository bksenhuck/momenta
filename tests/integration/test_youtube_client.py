"""Adapter integration against a simulated YouTube Data API (httpx.MockTransport).

Payloads follow the documented v3 API format. Tests against the real API
live in ``test_youtube_live.py`` (``network`` marker).
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest

import factories
from momenta.core.exceptions import QuotaExceededError, ResourceNotFoundError
from momenta.ingestion.youtube import CollectionConfig, YouTubeDataApiClient
from momenta.ingestion.youtube.parsing import parse_iso8601_duration


def _thread(i: int, replies: int, embedded: int) -> dict[str, Any]:
    return {
        "id": f"t{i}",
        "snippet": {
            "videoId": "v1",
            "totalReplyCount": replies,
            "topLevelComment": {
                "id": f"t{i}",
                "snippet": {
                    "authorDisplayName": f"user{i}",
                    "authorChannelId": {"value": f"UCuser{i}"},
                    "textOriginal": f"comentário {i} em 12:3{i % 10}",
                    "textDisplay": f'<a href="...">12:3{i % 10}</a>',
                    "likeCount": i,
                    "publishedAt": "2026-01-01T10:00:00Z",
                },
            },
        },
        "replies": {
            "comments": [
                {
                    "id": f"t{i}.r{j}",
                    "snippet": {
                        "parentId": f"t{i}",
                        "authorDisplayName": f"replier{j}",
                        "authorChannelId": {"value": f"UCrep{j}"},
                        "textOriginal": f"resposta {j}",
                        "likeCount": 0,
                        "publishedAt": f"2026-01-01T11:0{j}:00Z",
                    },
                }
                for j in range(embedded)
            ]
        },
    }


def _video(vid: str, duration: str, privacy: str = "public", live: str = "none") -> dict[str, Any]:
    return {
        "id": vid,
        "snippet": {
            "channelId": "UC1",
            "title": f"Ep {vid}",
            "publishedAt": "2026-01-01T00:00:00Z",
            "liveBroadcastContent": live,
        },
        "contentDetails": {"duration": duration},
        "statistics": {"viewCount": "10", "likeCount": "2", "commentCount": "300"},
        "status": {"privacyStatus": privacy},
    }


class FakeApi:
    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.fail_once: dict[str, int] = {}

    def __call__(self, request: httpx.Request) -> httpx.Response:  # noqa: PLR0911, PLR0912
        self.requests.append(request)
        resource = request.url.path.rsplit("/", 1)[-1]
        p = request.url.params
        if self.fail_once.get(resource):
            self.fail_once[resource] -= 1
            return httpx.Response(503, json={"error": {"message": "backend"}})
        if resource == "channels":
            if p["id"] != "UC1":
                return httpx.Response(200, json={"items": []})
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": "UC1",
                            "snippet": {"title": "Canal", "description": ""},
                            "contentDetails": {"relatedPlaylists": {"uploads": "UU1"}},
                        }
                    ]
                },
            )
        if resource == "playlists":
            if p["id"] != "PL1":
                return httpx.Response(200, json={"items": []})
            snippet = {"title": "Best of", "channelId": "UC1", "channelTitle": "Canal"}
            return httpx.Response(200, json={"items": [{"id": "PL1", "snippet": snippet}]})
        if resource == "playlistItems":
            if p["playlistId"] == "PL1":
                ids = ["v3", "short", "v1"]
                return httpx.Response(
                    200, json={"items": [{"contentDetails": {"videoId": i}} for i in ids]}
                )
            ids = ["short", "live", "priv", "v1", "gone", "v2", "v3"]
            return httpx.Response(
                200, json={"items": [{"contentDetails": {"videoId": i}} for i in ids]}
            )
        if resource == "videos":
            catalog = {
                "short": _video("short", "PT45S"),
                "live": _video("live", "P0D", live="live"),
                "priv": _video("priv", "PT1H", privacy="unlisted"),
                "v1": _video("v1", "PT1H2M3S"),
                "v2": _video("v2", "PT50M"),
                "v3": _video("v3", "PT2H"),
            }
            items = [catalog[i] for i in p["id"].split(",") if i in catalog]
            return httpx.Response(200, json={"items": items})
        if resource == "commentThreads":
            if p["videoId"] == "disabled":
                return httpx.Response(
                    403,
                    json={"error": {"errors": [{"reason": "commentsDisabled"}], "message": "off"}},
                )
            if p["videoId"] == "quota":
                return httpx.Response(
                    403, json={"error": {"errors": [{"reason": "quotaExceeded"}], "message": "q"}}
                )
            assert p["textFormat"] == "plainText"
            page = p.get("pageToken")
            if page is None:
                return httpx.Response(
                    200, json={"items": [_thread(i, 2, 2) for i in range(3)], "nextPageToken": "P2"}
                )
            return httpx.Response(200, json={"items": [_thread(3, 8, 5), _thread(4, 0, 0)]})
        if resource == "comments":
            parent = p["parentId"]
            page = p.get("pageToken")
            start = 0 if page is None else 5
            items = [
                {
                    "id": f"{parent}.x{j}",
                    "snippet": {
                        "parentId": parent,
                        "authorDisplayName": f"rr{j}",
                        "authorChannelId": {"value": f"UCrr{j}"},
                        "textOriginal": f"extra {j}",
                        "likeCount": 1,
                        "publishedAt": "2026-01-02T00:00:00Z",
                    },
                }
                for j in range(start, min(start + 5, 8))
            ]
            body: dict[str, Any] = {"items": items}
            if page is None:
                body["nextPageToken"] = "R2"
            return httpx.Response(200, json=body)
        return httpx.Response(404, json={"error": {"message": "nope"}})


@pytest.fixture
def api() -> FakeApi:
    return FakeApi()


def client(api: FakeApi, **cfg: Any) -> YouTubeDataApiClient:
    http = httpx.Client(transport=httpx.MockTransport(api))
    return YouTubeDataApiClient("KEY", CollectionConfig(**cfg), http, sleep=lambda _: None)


def test_duration_parsing() -> None:
    assert parse_iso8601_duration("PT1H2M3S") == 3723
    assert parse_iso8601_duration("P1DT1S") == 86401
    assert parse_iso8601_duration("P0D") == 0
    with pytest.raises(ValueError):
        parse_iso8601_duration("1h")


def test_lists_only_public_full_episodes(api: FakeApi) -> None:
    yt = client(api)
    channel = yt.get_channel("UC1")
    videos = yt.list_videos(channel, limit=10, min_duration_seconds=600)
    assert [v.id for v in videos] == ["v1", "v2", "v3"]
    assert videos[0].duration_seconds == 3723
    assert yt.list_videos(channel, limit=2, min_duration_seconds=600)[-1].id == "v2"


def test_playlist_keeps_order_and_skips_short_videos(api: FakeApi) -> None:
    yt = client(api)
    playlist = yt.get_playlist("PL1")
    assert (playlist.title, playlist.channel_id, playlist.channel_title) == (
        "Best of",
        "UC1",
        "Canal",
    )
    videos = yt.list_playlist_videos("PL1", min_duration_seconds=600)
    assert [v.id for v in videos] == ["v3", "v1"]
    assert [v.id for v in yt.list_playlist_videos("PL1", limit=1)] == ["v3"]
    with pytest.raises(ResourceNotFoundError):
        yt.get_playlist("PLnope")


def test_unknown_channel(api: FakeApi) -> None:
    with pytest.raises(ResourceNotFoundError):
        client(api).get_channel("UCnope")


def test_paginates_threads_and_completes_replies(api: FakeApi) -> None:
    yt = client(api)
    video = yt.get_videos(["v1"])[0]
    coll = yt.get_comments(video, max_comments=100)
    assert [c.id for c in coll.comments] == ["t0", "t1", "t2", "t3", "t4"]
    t3 = next(c for c in coll.comments if c.id == "t3")
    assert t3.reply_count == 8
    assert len(t3.replies) == 8  # 5 embedded replaced by 8 via paginated comments.list
    assert t3.replies_complete
    assert coll.comments[0].text.startswith("comentário 0")  # textOriginal, not HTML
    assert coll.comments[0].author_id == "UCuser0"
    reply_calls = [r for r in api.requests if r.url.path.endswith("/comments")]
    assert len(reply_calls) == 2


def test_respects_max_comments(api: FakeApi) -> None:
    yt = client(api)
    coll = yt.get_comments(yt.get_videos(["v1"])[0], max_comments=2)
    assert len(coll.comments) == 2 and coll.truncated


def test_comments_disabled_is_not_an_error(api: FakeApi) -> None:
    coll = client(api).get_comments(factories.video("disabled"), max_comments=10)
    assert coll.comments_disabled and coll.comments == ()


def test_quota_exceeded_from_api(api: FakeApi) -> None:
    with pytest.raises(QuotaExceededError):
        client(api).get_comments(factories.video("quota"), max_comments=10)


def test_local_quota_budget(api: FakeApi) -> None:
    yt = client(api, quota_budget=2)
    with pytest.raises(QuotaExceededError, match="budget"):
        yt.get_comments(factories.video("v1"), max_comments=100)
    assert yt.quota.used == 2


def test_transient_errors_are_retried(api: FakeApi) -> None:
    api.fail_once["channels"] = 2
    assert client(api).get_channel("UC1").uploads_playlist_id == "UU1"


def test_api_key_sent_but_never_logged(api: FakeApi, caplog: pytest.LogCaptureFixture) -> None:
    api.fail_once["channels"] = 1
    client(api).get_channel("UC1")
    assert api.requests[0].url.params["key"] == "KEY"
    assert "KEY" not in " ".join(r.getMessage() for r in caplog.records if "key=" in r.getMessage())
