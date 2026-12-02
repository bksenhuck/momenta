from __future__ import annotations

import json
import logging

import pytest
import typer

from momenta.cli.options import normalize_playlist_id, normalize_video_id
from momenta.core.exceptions import ConfigurationError, TransientServiceError
from momenta.infrastructure.http import with_retries
from momenta.infrastructure.logging import (
    JsonFormatter,
    SecretRedactingFilter,
    log_context,
    redact,
    register_secret,
)
from momenta.infrastructure.settings import AppConfig, Settings, fingerprint, load_config


def test_redacts_registered_secrets_and_key_params() -> None:
    register_secret("SUPERSECRETKEY123")
    assert "SUPERSECRETKEY123" not in redact("error with SUPERSECRETKEY123")
    assert redact("https://x/y?part=a&key=abc123&b=2") == "https://x/y?part=a&key=***&b=2"


def test_json_log_contains_context_and_no_secret() -> None:
    register_secret("TOPSECRET")
    record = logging.LogRecord(
        "momenta.x", logging.INFO, __file__, 1, "failed TOPSECRET", None, None
    )
    with log_context(video_id="abc", stage="collect"):
        from momenta.infrastructure.logging import _ContextFilter

        _ContextFilter().filter(record)
    SecretRedactingFilter().filter(record)
    payload = json.loads(JsonFormatter().format(record))
    assert payload["video_id"] == "abc" and payload["stage"] == "collect"
    assert "TOPSECRET" not in payload["msg"]


def test_retries_transient_then_succeeds() -> None:
    calls = []

    def flaky() -> str:
        calls.append(1)
        if len(calls) < 3:
            raise TransientServiceError("503")
        return "ok"

    assert with_retries(flaky, sleep=lambda _: None) == "ok"
    assert len(calls) == 3


def test_retries_give_up() -> None:
    def always() -> None:
        raise TransientServiceError("down")

    with pytest.raises(TransientServiceError, match="3 attempts"):
        with_retries(always, max_attempts=3, sleep=lambda _: None)


def test_non_transient_not_retried() -> None:
    calls = []

    def bad() -> None:
        calls.append(1)
        raise ValueError("bug")

    with pytest.raises(ValueError):
        with_retries(bad, sleep=lambda _: None)
    assert len(calls) == 1


def test_settings_require_api_key() -> None:
    with pytest.raises(ConfigurationError, match="MOMENTA_YOUTUBE_API_KEY"):
        Settings().require_api_key()


def test_config_validation(tmp_path) -> None:  # type: ignore[no-untyped-def]
    p = tmp_path / "c.yaml"
    p.write_text("aggregation:\n  weights: {timestamps: -1}\n")
    with pytest.raises(ConfigurationError):
        load_config(p)
    p.write_text("desconhecido: 1\n")
    with pytest.raises(ConfigurationError):
        load_config(p)
    with pytest.raises(ConfigurationError):
        load_config(tmp_path / "does-not-exist.yaml")


def test_fingerprint_changes_with_params() -> None:
    a, b = AppConfig(), AppConfig()
    assert fingerprint(a.timestamps) == fingerprint(b.timestamps)
    c = a.timestamps.model_copy(update={"window_seconds": 99})
    assert fingerprint(a.timestamps) != fingerprint(c)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("Tq5ctdXE3EQ", "Tq5ctdXE3EQ"),
        ("https://www.youtube.com/watch?v=Tq5ctdXE3EQ", "Tq5ctdXE3EQ"),
        ("https://www.youtube.com/watch?v=Tq5ctdXE3EQ&t=30s", "Tq5ctdXE3EQ"),
        ("https://youtu.be/Tq5ctdXE3EQ?si=x", "Tq5ctdXE3EQ"),
        ("youtube.com/live/Tq5ctdXE3EQ", "Tq5ctdXE3EQ"),
    ],
)
def test_normalize_video_id(value: str, expected: str) -> None:
    assert normalize_video_id(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        "PLabc123",
        "https://youtube.com/playlist?list=PLabc123&si=teLVbn259_i6ITmb",
        "https://www.youtube.com/watch?v=Tq5ctdXE3EQ&list=PLabc123&index=2",
        "youtube.com/playlist?list=PLabc123",
    ],
)
def test_normalize_playlist_id(value: str) -> None:
    assert normalize_playlist_id(value) == "PLabc123"


def test_normalize_playlist_id_rejects_url_without_list() -> None:
    with pytest.raises(typer.BadParameter):
        normalize_playlist_id("https://www.youtube.com/watch?v=Tq5ctdXE3EQ")
