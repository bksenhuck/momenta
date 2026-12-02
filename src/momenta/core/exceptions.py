"""Momenta exception hierarchy.

Rule: external integrations convert their specific errors into these exceptions,
so the pipeline decides (continue, skip video, abort) without knowing
details of httpx, SQLAlchemy, yt-dlp, etc.
"""

from __future__ import annotations


class MomentaError(Exception):
    """Erro base."""


class ConfigurationError(MomentaError):
    """Invalid or missing configuration (e.g. the API key)."""


# ----------------------------------------------------------------- external integrations


class ExternalServiceError(MomentaError):
    """External service failure."""

    transient: bool = False


class TransientServiceError(ExternalServiceError):
    """Transient failure (timeout, 5xx, rate limit) - eligible for retry."""

    transient = True


class QuotaExceededError(ExternalServiceError):
    """API quota exhausted (daily or local budget). Retrying does not help."""


class ResourceNotFoundError(ExternalServiceError):
    """Channel/video does not exist, was removed or is private."""


class CommentsDisabledError(ExternalServiceError):
    """Comments are disabled on the video."""


# ----------------------------------------------------------------- domain/pipeline


class DataUnavailableError(MomentaError):
    """Data required by a stage is unavailable (e.g. no transcript)."""


class StageError(MomentaError):
    """A pipeline stage failed for a specific video."""

    def __init__(self, stage: str, video_id: str, cause: BaseException) -> None:
        super().__init__(f"[{stage}] video {video_id}: {cause}")
        self.stage = stage
        self.video_id = video_id
        self.cause = cause
