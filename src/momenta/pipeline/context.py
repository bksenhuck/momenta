"""Composition root: builds concrete adapters from the configuration.

Heavy dependencies (ML models, HTTP client, yt-dlp) are created on
demand, so commands that do not use them (e.g. ``report``) do not load them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

from momenta.analysis.replay.provider import YtDlpReplayProvider
from momenta.analysis.semantic.embedders import HashingEmbedder, SentenceTransformerEmbedder
from momenta.core.interfaces import Embedder, ReplayProvider, YouTubeGateway
from momenta.extraction.store import VideoStore
from momenta.infrastructure.http import default_client
from momenta.infrastructure.settings import AppConfig, Settings
from momenta.ingestion.youtube.client import YouTubeDataApiClient
from momenta.storage import Database, SqlRepository
from momenta.transcription.service import TranscriptionService, build_transcription_service


@dataclass
class RunOptions:
    force: bool = False  # recompute analyses (never re-collects nor re-transcribes)
    # fetch external data again: episode list, comments, Most Replayed
    refresh_comments: bool = False
    retranscribe: bool = False
    skip_transcription: bool = False  # do not create new transcripts (saved ones are used)
    heatmap: bool | None = None  # None => follows config.replay.enabled


@dataclass
class PipelineContext:
    settings: Settings
    config: AppConfig
    options: RunOptions = field(default_factory=RunOptions)
    # Optional injections (tests / alternative implementations)
    gateway_override: YouTubeGateway | None = None
    embedder_override: Embedder | None = None
    replay_override: ReplayProvider | None = None
    transcription_override: TranscriptionService | None = None

    @cached_property
    def db(self) -> Database:
        db = Database(self.settings.resolved_database_url)
        db.upgrade()
        return db

    @cached_property
    def store(self) -> VideoStore:
        """Results of every step, in ``<data_dir>/videos/<video_id>/<step>.json``."""
        return VideoStore(self.settings.data_dir / "videos")

    @cached_property
    def repo(self) -> SqlRepository:
        return SqlRepository(self.db)

    @cached_property
    def gateway(self) -> YouTubeGateway:
        if self.gateway_override is not None:
            return self.gateway_override
        return YouTubeDataApiClient(
            self.settings.require_api_key(), self.config.collection, default_client()
        )

    @cached_property
    def embedder(self) -> Embedder:
        if self.embedder_override is not None:
            return self.embedder_override
        cfg = self.config.semantic
        if cfg.embedder == "hashing":
            return HashingEmbedder()
        return SentenceTransformerEmbedder(
            cfg.model,
            device=cfg.device,
            batch_size=cfg.batch_size,
            max_seq_length=cfg.max_seq_length,
            query_prefix=cfg.query_prefix,
            passage_prefix=cfg.passage_prefix,
        )

    @cached_property
    def replay_provider(self) -> ReplayProvider:
        return self.replay_override or YtDlpReplayProvider()

    @cached_property
    def transcription(self) -> TranscriptionService:
        if self.transcription_override is not None:
            return self.transcription_override
        return build_transcription_service(self.config.transcription, self.settings.data_dir)

    @property
    def replay_enabled(self) -> bool:
        if self.options.heatmap is not None:
            return self.options.heatmap
        return self.config.replay.enabled
