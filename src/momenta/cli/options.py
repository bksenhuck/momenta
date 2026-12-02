"""Shared options and building the context from the CLI."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from momenta.infrastructure.logging import configure_logging
from momenta.infrastructure.settings import AppConfig, Settings, load_config
from momenta.pipeline import PipelineContext, RunOptions

ChannelOpt = Annotated[str | None, typer.Option("--channel-id", "-c", help="Channel ID (UC...).")]
VideoOpt = Annotated[
    list[str] | None,
    typer.Option("--video-id", "-v", help="Video ID or URL (repeatable)."),
]
PlaylistOpt = Annotated[
    str | None,
    typer.Option("--playlist", "-p", help="Playlist ID or URL (every episode of it, in order)."),
]
LimitOpt = Annotated[int, typer.Option("--limit", "-n", min=1, help="Maximum number of episodes.")]
OptionalLimitOpt = Annotated[
    int | None,
    typer.Option(
        "--limit", "-n", min=1, help="Maximum number of episodes (default: 5; whole playlist)."
    ),
]
DEFAULT_LIMIT = 5
ForceOpt = Annotated[bool, typer.Option("--force", help="Ignore saved analyses and recompute.")]
ConfigOpt = Annotated[
    Path | None,
    typer.Option("--config", help="YAML configuration file (default: MOMENTA_CONFIG)."),
]
VerboseOpt = Annotated[bool, typer.Option("--verbose", help="Logs detalhados (DEBUG).")]


def normalize_video_id(value: str) -> str:
    """Accept a bare ID or youtube.com/watch?v=, youtu.be/, /shorts/, /live/ URLs."""
    from urllib.parse import parse_qs, urlparse

    v = value.strip()
    if "/" not in v and "?" not in v:
        return v
    url = urlparse(v if "://" in v else f"https://{v}")
    if url.hostname and url.hostname.endswith("youtu.be"):
        return url.path.lstrip("/").split("/")[0]
    if "v" in parse_qs(url.query):
        return parse_qs(url.query)["v"][0]
    parts = [p for p in url.path.split("/") if p]
    if len(parts) >= 2 and parts[0] in {"shorts", "live", "embed"}:
        return parts[1]
    raise typer.BadParameter(f"could not extract the video ID from: {value}")


def normalize_playlist_id(value: str) -> str:
    """Accept a bare ID or any youtube.com URL with ``list=`` (playlist or watch page)."""
    from urllib.parse import parse_qs, urlparse

    v = value.strip()
    if "/" not in v and "?" not in v:
        return v
    url = urlparse(v if "://" in v else f"https://{v}")
    if "list" in parse_qs(url.query):
        return parse_qs(url.query)["list"][0]
    raise typer.BadParameter(f"could not extract the playlist ID from: {value}")


def build_context(
    config_path: Path | None,
    verbose: bool,
    options: RunOptions | None = None,
) -> PipelineContext:
    settings = Settings()
    configure_logging("DEBUG" if verbose else settings.log_level, settings.log_format)
    path = config_path or settings.config
    config = load_config(path) if path.exists() else AppConfig()
    return PipelineContext(settings=settings, config=config, options=options or RunOptions())


def require_target(
    channel_id: str | None, video_ids: list[str] | None, playlist: str | None = None
) -> None:
    if sum(map(bool, (channel_id, video_ids, playlist))) == 0:
        raise typer.BadParameter("provide --channel-id, --video-id or --playlist")
    if playlist and (channel_id or video_ids):
        raise typer.BadParameter("--playlist cannot be combined with --channel-id/--video-id")
